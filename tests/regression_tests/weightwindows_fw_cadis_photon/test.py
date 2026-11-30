from pathlib import Path

import numpy as np
import openmc

from tests.testing_harness import WeightWindowPyAPITestHarness

GROUP_EDGES = [1.0e3, 1.0e5, 5.0e5, 2.0e6]


def photon_slab_model():
    """Three-group photon slab with source, shield, and detector regions."""
    groups = openmc.mgxs.EnergyGroups(group_edges=GROUP_EDGES)
    photon = openmc.XSdata('photon', groups)
    photon.order = 0
    photon.set_total([0.20, 0.30, 0.60])
    photon.set_absorption([0.04, 0.10, 0.45])
    # Production matrix indexed by (incoming group, outgoing group, order). The
    # first row produces more photons than it scatters (as with annihilation
    # and fluorescence), so the adjoint solve has to transpose production, not
    # just scattering.
    photon.set_scatter_matrix(np.array([
        [[0.08], [0.06], [0.04]],
        [[0.0], [0.12], [0.08]],
        [[0.0], [0.0], [0.15]],
    ]))
    mgxs = openmc.MGXSLibrary(groups, particle_type='photon')
    mgxs.add_xsdata(photon)
    mgxs.export_to_hdf5('mgxs.h5')

    material = openmc.Material()
    material.set_density('macro', 1.0)
    material.add_macroscopic('photon')

    left = openmc.XPlane(0.0, boundary_type='vacuum')
    x1 = openmc.XPlane(4.0)
    x2 = openmc.XPlane(16.0)
    right = openmc.XPlane(20.0, boundary_type='vacuum')
    yz = (+openmc.YPlane(-1.0, boundary_type='reflective') &
          -openmc.YPlane(1.0, boundary_type='reflective') &
          +openmc.ZPlane(-1.0, boundary_type='reflective') &
          -openmc.ZPlane(1.0, boundary_type='reflective'))
    source_cell = openmc.Cell(
        name='source', fill=material, region=+left & -x1 & yz)
    shield_cell = openmc.Cell(
        name='shield', fill=material, region=+x1 & -x2 & yz)
    detector_cell = openmc.Cell(
        name='detector', fill=material, region=+x2 & -right & yz)

    model = openmc.Model()
    model.geometry = openmc.Geometry([source_cell, shield_cell, detector_cell])
    model.materials = openmc.Materials([material])
    model.materials.cross_sections = 'mgxs.h5'

    sr_mesh = openmc.RegularMesh()
    sr_mesh.dimension = (20, 1, 1)
    sr_mesh.lower_left = (0.0, -1.0, -1.0)
    sr_mesh.upper_right = (20.0, 1.0, 1.0)

    model.settings.energy_mode = 'multi-group'
    model.settings.run_mode = 'fixed source'
    model.settings.photon_transport = True
    model.settings.batches = 20
    model.settings.inactive = 10
    model.settings.particles = 200
    model.settings.source = openmc.IndependentSource(
        particle='photon',
        energy=openmc.stats.Discrete([1.0e6], [1.0]),
        constraints={'domains': [source_cell]})
    model.settings.random_ray = {
        'distance_inactive': 20.0,
        'distance_active': 100.0,
        'ray_source': openmc.IndependentSource(
            particle='photon',
            space=openmc.stats.Box((0.0, -1.0, -1.0), (20.0, 1.0, 1.0))),
        'source_region_meshes': [(sr_mesh, [model.geometry.root_universe])],
    }

    return model


class PhotonWeightWindowTestHarness(WeightWindowPyAPITestHarness):
    def _get_results(self):
        # If the weight window tally did not score photons, every bound would
        # be zero
        ww = openmc.WeightWindowsList.from_hdf5()[0]
        if ww.particle_type != openmc.ParticleType.PHOTON:
            raise AssertionError('Expected photon weight windows')
        if not np.all(ww.lower_ww_bounds > 0.0):
            raise AssertionError(
                'Photon FW-CADIS weight windows must be nonzero everywhere')
        return super()._get_results()

    def _cleanup(self):
        super()._cleanup()
        Path('mgxs.h5').unlink(missing_ok=True)


def test_weightwindows_fw_cadis_photon():
    model = photon_slab_model()

    ww_mesh = openmc.RegularMesh()
    ww_mesh.dimension = (10, 1, 1)
    ww_mesh.lower_left = (0.0, -1.0, -1.0)
    ww_mesh.upper_right = (20.0, 1.0, 1.0)
    wwg = openmc.WeightWindowGenerator(
        method='fw_cadis', mesh=ww_mesh, energy_bounds=GROUP_EDGES,
        particle_type='photon', max_realizations=model.settings.batches)
    model.settings.weight_window_generators = wwg

    harness = PhotonWeightWindowTestHarness('statepoint.20.h5', model)
    harness.main()
