/*
 * This file is part of the GROMACS molecular simulation package.
 *
 * Copyright 2026- The GROMACS Authors
 * and the project initiators Erik Lindahl, Berk Hess and David van der Spoel.
 * Consult the AUTHORS/COPYING files and https://www.gromacs.org for details.
 *
 * GROMACS is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public License
 * as published by the Free Software Foundation; either version 2.1
 * of the License, or (at your option) any later version.
 *
 * GROMACS is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with GROMACS; if not, see
 * https://www.gnu.org/licenses, or write to the Free Software Foundation,
 * Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA.
 *
 * If you want to redistribute modifications to GROMACS, please
 * consider that scientific software is very special. Version
 * control is crucial - bugs must be traceable. We will be happy to
 * consider code for inclusion in the official distribution, but
 * derived work must be properly licensed. Other licenses are available.
 *
 * To help us fund GROMACS development, we humbly ask that you cite
 * the research papers on the package. Check out https://www.gromacs.org.
 */
/*! \internal \file
 * \brief
 * Removes the classical non-bonded interaction between embedded (Metatomic)
 * atoms at every distance.
 *
 * With metatomic-oniom, E_MM(embedded) is subtracted. The embedded atoms keep
 * the exclusions of their force field (bonded neighbours), and every other
 * pair of embedded atoms stays an ordinary non-bonded pair for the kernels.
 * The correction removes what the kernels and the reciprocal sum compute for
 * a pair, with the same functional forms:
 *
 * - A pair the topology does not exclude: within the cut-offs the kernels
 *   compute the Lennard-Jones and the real-space Coulomb interaction, and the
 *   reciprocal sum adds q_i q_j erf(beta r)/r at every distance. The
 *   correction is minus the Lennard-Jones interaction for r < rvdw, and for
 *   Ewald/PME -q_i q_j (1/r - shift) for r < rcoulomb and
 *   -q_i q_j erf(beta r)/r beyond; for reaction-field and plain cut-off
 *   -q_i q_j (1/r + k_rf r^2 - c_rf) for r < rcoulomb.
 * - A pair the topology excludes: the kernels remove the reciprocal-space
 *   pair with -q_i q_j erf(beta r)/r for r < rcoulomb only (Ewald/PME), or
 *   leave q_i q_j (k_rf r^2 - c_rf) for r < rcoulomb (reaction-field). The
 *   correction is -q_i q_j erf(beta r)/r for r >= rcoulomb, respectively
 *   minus the reaction-field term for r < rcoulomb.
 *
 * Only the pairs that stay within the cut-off are excluded, because the
 * kernels treat an excluded pair only while it is in the pair list. A pair
 * that enters the cut-off between two pair searches is missing from the
 * list. For an excluded pair that would drop q_i q_j erf(beta r)/r, tens of
 * kJ/mol; for a pair that is not excluded it drops the real-space
 * interaction at the cut-off, which is what the Verlet buffer is sized for.
 *
 * The classical non-bonded energy between embedded atoms is then zero at all
 * distances, apart from the constant reaction-field self term.
 *
 * \author Eric Boittier <eric.boittier@epfl.ch>
 * \ingroup module_applied_forces
 */
#ifndef GMX_APPLIED_FORCES_METATOMIC_EMBEDDED_COULOMB_CORRECTION_H
#define GMX_APPLIED_FORCES_METATOMIC_EMBEDDED_COULOMB_CORRECTION_H

#include <vector>

#include "gromacs/domdec/localatomset.h"
#include "gromacs/mdtypes/iforceprovider.h"
#include "gromacs/utility/arrayref.h"
#include "gromacs/utility/real.h"
#include "gromacs/utility/vectypes.h"

struct interaction_const_t;
struct t_pbc;
enum class PbcType : int;

namespace gmx
{

class MpiComm;

//! The pairs of embedded atoms that the kernels treat as ordinary non-bonded pairs.
struct EmbeddedPairInteractions
{
    //! For each atom, the atoms with a higher index that the topology excludes from it, ascending.
    std::vector<std::vector<int>> exclusions;
    //! Lennard-Jones type of each atom.
    std::vector<int> ljTypes;
    //! Number of Lennard-Jones types.
    int numLJTypes = 0;
    //! C6 of each pair of types, numLJTypes * numLJTypes values.
    std::vector<double> c6;
    //! C12 of each pair of types.
    std::vector<double> c12;
};

//! Energy, forces and virial of the embedded Coulomb correction.
struct EmbeddedCoulombCorrection
{
    //! Coulomb correction energy (kJ/mol).
    double energy = 0;
    //! Coulomb energy per energy-group pair, indexed with GID().
    std::vector<double> groupPairEnergies;
    //! Lennard-Jones correction energy (kJ/mol).
    double ljEnergy = 0;
    //! Lennard-Jones energy per energy-group pair, indexed with GID().
    std::vector<double> ljGroupPairEnergies;
    //! Force on each embedded atom (kJ/mol/nm).
    std::vector<RVec> forces;
    //! Virial, -0.5 sum_pairs dx_ij (x) f_i.
    matrix virial = { { 0 } };
    //! Number of pairs that contributed.
    int numPairs = 0;
};

/*! \brief Correction for the classical Coulomb interaction between embedded atoms.
 *
 * Every pair of \p x is treated as excluded, with the minimum-image distance.
 * Only Ewald-family and reaction-field (including plain cut-off) electrostatics
 * are supported.
 *
 * \param[in] x       Positions of the embedded atoms.
 * \param[in] q       Their charges.
 * \param[in] pbc     Periodic boundary conditions.
 * \param[in] ic      Non-bonded interaction constants.
 * \param[in] energyGroups     Energy group of each atom, empty for a single group.
 * \param[in] numEnergyGroups  Number of energy groups.
 * \param[in] sites   Site of each atom, empty for a single site; only pairs within a site
 *                    are corrected, as the classical interaction between sites is kept.
 * \param[in] numThreads  OpenMP threads for the pair loop.
 * \param[in] pairs   Exclusions and Lennard-Jones parameters of the atoms; without them
 *                    every pair is treated as excluded.
 */
EmbeddedCoulombCorrection computeEmbeddedCoulombCorrection(ArrayRef<const RVec>       x,
                                                           ArrayRef<const real>       q,
                                                           const t_pbc&               pbc,
                                                           const interaction_const_t& ic,
                                                           ArrayRef<const int> energyGroups    = {},
                                                           int                 numEnergyGroups = 1,
                                                           ArrayRef<const int> sites           = {},
                                                           int                 numThreads      = 1,
                                                           const EmbeddedPairInteractions* pairs = nullptr);

/*! \brief Force provider applying computeEmbeddedCoulombCorrection() to the embedded atoms.
 *
 * With domain decomposition, the embedded positions are summed over ranks,
 * each rank evaluates all pairs and applies forces to its home atoms, and the
 * main rank adds the energy and virial. The energies go to the Coulomb (SR)
 * and LJ (SR) terms, next to the pair interactions of the kernels.
 */
class EmbeddedCoulombCorrectionProvider final : public IForceProvider
{
public:
    /*! \param[in] atoms         Embedded atoms, collective index = embedded index.
     *  \param[in] charges       Charge of each embedded atom.
     *  \param[in] energyGroups  Energy group of each embedded atom.
     *  \param[in] numEnergyGroups  Number of energy groups.
     *  \param[in] pbcType       Periodic boundary conditions.
     *  \param[in] mpiComm       Communicator of the simulation.
     *  \param[in] sites         Site of each embedded atom, empty for a single site.
     *  \param[in] pairs         Exclusions and Lennard-Jones parameters of the embedded atoms.
     */
    EmbeddedCoulombCorrectionProvider(const LocalAtomSet&      atoms,
                                      std::vector<real>        charges,
                                      std::vector<int>         energyGroups,
                                      int                      numEnergyGroups,
                                      PbcType                  pbcType,
                                      const MpiComm&           mpiComm,
                                      std::vector<int>         sites = {},
                                      EmbeddedPairInteractions pairs = {});

    void calculateForces(const ForceProviderInput& input, ForceProviderOutput* output) override;

private:
    LocalAtomSet             atoms_;
    std::vector<real>        charges_;
    std::vector<int>         energyGroups_;
    int                      numEnergyGroups_;
    std::vector<int>         sites_;
    EmbeddedPairInteractions pairs_;
    PbcType                  pbcType_;
    const MpiComm&           mpiComm_;
    //! Position of every embedded atom, summed over ranks.
    std::vector<double> positions_;
};

} // namespace gmx

#endif
