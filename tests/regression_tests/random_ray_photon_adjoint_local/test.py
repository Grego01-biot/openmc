from pathlib import Path

import numpy as np
import openmc
import pytest
from openmc.utility_funcs import change_directory

from tests.regression_tests import config
from tests.testing_harness import TolerantPyAPITestHarness

GROUP_EDGES = [1.0e3, 1.0e5, 5.0e5, 2.0e6]

# Forward source spectrum (two lines in the upper two groups)
SOURCE_ENERGIES = [3.0e5, 1.0e6]
SOURCE_PROBS = [0.3, 0.7]

# Detector response used as the adjoint source (one line per group)
RESPONSE_ENERGIES = [5.0e4, 3.0e5, 1.25e6]
RESPONSE_WEIGHTS = [0.2, 1.0, 3.0]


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
        energy=openmc.stats.Discrete(SOURCE_ENERGIES, SOURCE_PROBS),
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


def detector_adjoint_source(model, energies=RESPONSE_ENERGIES,
                            weights=RESPONSE_WEIGHTS):
    """Photon detector response used as a local adjoint source."""
    detector_cell = model.geometry.get_cells_by_name('detector')[0]
    return openmc.IndependentSource(
        particle='photon',
        energy=openmc.stats.Discrete(energies, weights),
        constraints={'domains': [detector_cell]})


class PhotonAdjointTestHarness(TolerantPyAPITestHarness):
    def _get_results(self, hash_output=False):
        # Upscatter through the transposed production matrix carries the
        # detector importance into every group, so the adjoint flux must be
        # positive in every mesh bin and group
        with openmc.StatePoint(self._sp_name) as statepoint:
            tally = statepoint.tallies[1]
            if not np.all(tally.mean > 0.0):
                raise AssertionError(
                    'Photon adjoint flux must be positive everywhere')
        return super()._get_results(hash_output)

    def _cleanup(self):
        super()._cleanup()
        Path('mgxs.h5').unlink(missing_ok=True)


def test_random_ray_photon_adjoint_local():
    model = photon_slab_model()

    mesh = openmc.RegularMesh()
    mesh.dimension = (5, 1, 1)
    mesh.lower_left = (0.0, -1.0, -1.0)
    mesh.upper_right = (20.0, 1.0, 1.0)
    tally = openmc.Tally(name='adjoint photon flux')
    tally.filters = [
        openmc.MeshFilter(mesh),
        openmc.EnergyFilter(GROUP_EDGES),
        openmc.ParticleFilter('photon'),
    ]
    tally.scores = ['flux']
    model.tallies = [tally]

    # With a user-defined adjoint source, only the adjoint solve runs
    model.settings.random_ray['adjoint'] = True
    model.settings.random_ray['adjoint_source'] = \
        detector_adjoint_source(model)

    harness = PhotonAdjointTestHarness('statepoint.20.h5', model)
    harness.main()


def _group_weights(energies, weights):
    """Normalized weight in each EnergyFilter bin (ascending energy)."""
    bins = np.searchsorted(GROUP_EDGES, energies) - 1
    group_weights = np.zeros(len(GROUP_EDGES) - 1)
    np.add.at(group_weights, bins, np.asarray(weights) / np.sum(weights))
    return group_weights


def _run_flux(model, cell):
    """Run the model and return the group fluxes tallied over a cell."""
    tally = openmc.Tally()
    tally.filters = [openmc.CellFilter([cell]),
                     openmc.EnergyFilter(GROUP_EDGES)]
    tally.scores = ['flux']
    model.tallies = [tally]
    sp_path = model.run(openmc_exec=config['exe'])
    with openmc.StatePoint(sp_path) as sp:
        return sp.tallies[tally.id].mean.ravel()


@pytest.mark.parametrize(
    ('source_spectrum', 'response_spectrum'),
    [
        # Spectra spread over several groups, as for a realistic source and
        # detector response
        ((SOURCE_ENERGIES, SOURCE_PROBS),
         (RESPONSE_ENERGIES, RESPONSE_WEIGHTS)),
        # Source only in the top group and response only in the bottom group.
        # Forward photons reach the response only by downscatter, so the
        # adjoint solve can only connect them through the transposed
        # production matrix.
        (([1.0e6], [1.0]), ([5.0e4], [1.0])),
    ],
    ids=['mixed', 'cross_group'],
)
def test_random_ray_photon_adjoint_reciprocity(
        tmp_path, source_spectrum, response_spectrum):
    """The detector response computed from the forward flux must match the one
    computed from the adjoint flux, <Q+, phi> = <Q, phi+>.

    Forward fluxes are normalized per source photon, while the adjoint flux is
    the response to the adjoint source as given (strength 1 per unit volume in
    the detector). Folding each flux with the other problem's source therefore
    gives the same response once the forward source is spread over the source
    cell volume.
    """
    with change_directory(tmp_path):
        model = photon_slab_model()
        model.settings.batches = 60
        model.settings.inactive = 20
        model.settings.particles = 1000
        source_cell = model.geometry.get_cells_by_name('source')[0]
        detector_cell = model.geometry.get_cells_by_name('detector')[0]
        model.settings.source = openmc.IndependentSource(
            particle='photon',
            energy=openmc.stats.Discrete(*source_spectrum),
            constraints={'domains': [source_cell]})
        forward_flux = _run_flux(model, detector_cell)

        model.settings.random_ray['adjoint'] = True
        model.settings.random_ray['adjoint_source'] = \
            detector_adjoint_source(model, *response_spectrum)
        adjoint_flux = _run_flux(model, source_cell)

    source_volume = 4.0 * 2.0 * 2.0
    forward_response = _group_weights(*response_spectrum) @ forward_flux
    adjoint_response = \
        _group_weights(*source_spectrum) @ adjoint_flux / source_volume
    assert forward_response == pytest.approx(adjoint_response, rel=0.02)
