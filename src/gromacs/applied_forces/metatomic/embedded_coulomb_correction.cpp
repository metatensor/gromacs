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
 * Implements the correction for the classical non-bonded interaction between
 * embedded atoms, see embedded_coulomb_correction.h.
 *
 * \author Eric Boittier <eric.boittier@epfl.ch>
 * \ingroup module_applied_forces
 */
#include "gmxpre.h"

#include "embedded_coulomb_correction.h"

#include <cmath>

#include <algorithm>
#include <vector>

#include "gromacs/math/units.h"
#include "gromacs/mdlib/gmx_omp_nthreads.h"
#include "gromacs/mdtypes/enerdata.h"
#include "gromacs/mdtypes/forceoutput.h"
#include "gromacs/mdtypes/group.h"
#include "gromacs/mdtypes/interaction_const.h"
#include "gromacs/mdtypes/md_enums.h"
#include "gromacs/pbcutil/pbc.h"
#include "gromacs/utility/exceptions.h"
#include "gromacs/utility/gmxomp.h"
#include "gromacs/utility/mpicomm.h"
#include "gromacs/utility/stringutil.h"

namespace gmx
{

EmbeddedCoulombCorrection computeEmbeddedCoulombCorrection(ArrayRef<const RVec>       x,
                                                           ArrayRef<const real>       q,
                                                           const t_pbc&               pbc,
                                                           const interaction_const_t& ic,
                                                           ArrayRef<const int>        energyGroups,
                                                           int                 numEnergyGroups,
                                                           ArrayRef<const int> sites,
                                                           int                 numThreads,
                                                           const EmbeddedPairInteractions* pairs)
{
    const auto& coulomb = ic.coulomb;
    const bool  ewald   = usingPmeOrEwald(coulomb.type);
    if (!ewald && !usingRF(coulomb.type) && coulomb.type != CoulombInteractionType::Cut)
    {
        GMX_THROW(NotImplementedError(
                formatString("metatomic-oniom supports Ewald, PME, reaction-field and cut-off "
                             "electrostatics, not %s.",
                             enumValueToString(coulomb.type))));
    }

    const int n = x.ssize();
    GMX_RELEASE_ASSERT(q.ssize() == n, "Need one charge per embedded atom");
    GMX_RELEASE_ASSERT(energyGroups.empty() || energyGroups.ssize() == n,
                       "Need one energy group per embedded atom");
    GMX_RELEASE_ASSERT(sites.empty() || sites.ssize() == n, "Need one site per embedded atom");
    GMX_RELEASE_ASSERT(
            pairs == nullptr
                    || (pairs->exclusions.size() == size_t(n) && pairs->ljTypes.size() == size_t(n)),
            "Need the exclusions and the Lennard-Jones type of each embedded atom");

    const auto& vdw     = ic.vdw;
    const auto  nonZero = [](double c) { return c != 0; };
    const bool  haveLJ  = pairs != nullptr
                        && (std::any_of(pairs->c6.begin(), pairs->c6.end(), nonZero)
                            || std::any_of(pairs->c12.begin(), pairs->c12.end(), nonZero));
    const auto modifier = vdw.modifier;
    if (haveLJ
        && (vdw.type != VanDerWaalsType::Cut
            || (modifier != InteractionModifiers::None && modifier != InteractionModifiers::PotShift
                && modifier != InteractionModifiers::ForceSwitch
                && modifier != InteractionModifiers::PotSwitch)))
    {
        GMX_THROW(NotImplementedError(formatString(
                "metatomic-oniom supports cut-off Lennard-Jones interactions without modifier or "
                "with a potential shift, force switch or potential switch, not %s with %s.",
                enumValueToString(vdw.type),
                enumValueToString(modifier))));
    }

    EmbeddedCoulombCorrection result;
    result.forces.assign(n, { 0, 0, 0 });
    result.groupPairEnergies.assign(numEnergyGroups * numEnergyGroups, 0.0);
    result.ljGroupPairEnergies.assign(numEnergyGroups * numEnergyGroups, 0.0);

    const double rvdw2 = vdw.cutoff * vdw.cutoff;
    const double shift = coulomb.modifier == InteractionModifiers::PotShift ? coulomb.ewaldShift : 0;
    const auto& disp = vdw.dispersionShift;
    const auto& rep  = vdw.repulsionShift;
    const auto& sw   = vdw.switchConstants;
    // Minus the Lennard-Jones interaction of the kernels: energy, and force over distance
    const auto ljCorrection = [&](double c6, double c12, double r2, double* v, double* fscal)
    {
        const double rinv2 = 1 / r2;
        const double rinv6 = rinv2 * rinv2 * rinv2;
        double       fr    = 12 * c12 * rinv6 * rinv6 - 6 * c6 * rinv6;
        double       e     = c12 * (rinv6 * rinv6 + rep.cpot) - c6 * (rinv6 + disp.cpot);
        if (modifier == InteractionModifiers::ForceSwitch || modifier == InteractionModifiers::PotSwitch)
        {
            const double r   = std::sqrt(r2);
            const double rsw = std::max(r - vdw.switchDistance, 0.0);
            if (modifier == InteractionModifiers::ForceSwitch)
            {
                fr += (-6 * c6 * (disp.c2 + disp.c3 * rsw) + 12 * c12 * (rep.c2 + rep.c3 * rsw))
                      * rsw * rsw * r;
                e += (-6 * c6 * (-disp.c2 / 3 - disp.c3 / 4 * rsw)
                      + 12 * c12 * (-rep.c2 / 3 - rep.c3 / 4 * rsw))
                     * rsw * rsw * rsw;
            }
            else
            {
                const double s  = 1 + (sw.c3 + (sw.c4 + sw.c5 * rsw) * rsw) * rsw * rsw * rsw;
                const double ds = (3 * sw.c3 + (4 * sw.c4 + 5 * sw.c5 * rsw) * rsw) * rsw * rsw;
                fr              = fr * s - r * e * ds;
                e *= s;
            }
        }
        *v     = -e;
        *fscal = -fr * rinv2;
    };

    const double rc2               = coulomb.cutoff * coulomb.cutoff;
    const double beta              = coulomb.ewaldCoeff;
    const double krf               = coulomb.reactionFieldCoefficient;
    const double crf               = coulomb.reactionFieldShift;
    const double twoBetaOverSqrtPi = 2 * beta / std::sqrt(M_PI);
    const auto   group = [&](int i) { return energyGroups.empty() ? 0 : energyGroups[i]; };

    // For an ML region of thousands of atoms this is millions of pairs per step, so the
    // pairs are split over the OpenMP threads: each thread accumulates into its own
    // forces, virial and energies, and the loop after the region sums them up.
    //
    // The buffers are sized here rather than inside the region, because the team can end
    // up smaller than the number asked for: OpenMP may be compiled out of this build, or
    // the runtime may hand back fewer threads under OMP_THREAD_LIMIT or dynamic
    // adjustment. The sum below visits every slot, so a slot that no thread ever reached
    // still has to hold a valid, zero-filled buffer rather than an empty vector.
    const int                              numThreadsUsed = std::max(1, std::min(numThreads, n));
    std::vector<EmbeddedCoulombCorrection> perThread(numThreadsUsed);
    for (auto& local : perThread)
    {
        local.forces.assign(n, { 0, 0, 0 });
        local.groupPairEnergies.assign(numEnergyGroups * numEnergyGroups, 0.0);
        local.ljGroupPairEnergies.assign(numEnergyGroups * numEnergyGroups, 0.0);
    }
#pragma omp parallel num_threads(numThreadsUsed)
    {
        try
        {
            auto& local = perThread[gmx_omp_get_thread_num()];
            // Rows get shorter with i; interleave them over the threads
#pragma omp for schedule(dynamic, 16)
            for (int i = 0; i < n; i++)
            {
                // exclusions of i in ascending order, walked along with j
                const std::vector<int>* excludedFromI = pairs ? &pairs->exclusions[i] : nullptr;
                size_t                  nextExcluded  = 0;
                for (int j = i + 1; j < n; j++)
                {
                    bool excluded = true;
                    if (excludedFromI)
                    {
                        while (nextExcluded < excludedFromI->size() && (*excludedFromI)[nextExcluded] < j)
                        {
                            nextExcluded++;
                        }
                        excluded = nextExcluded < excludedFromI->size()
                                   && (*excludedFromI)[nextExcluded] == j;
                    }
                    if (!sites.empty() && sites[i] != sites[j])
                    {
                        continue;
                    }
                    const double qq = coulomb.epsfac * q[i] * q[j];
                    RVec         dxr;
                    pbc_dx_aiuc(&pbc, x[i], x[j], dxr);
                    const DVec   dx(dxr[XX], dxr[YY], dxr[ZZ]);
                    const double r2 = dx.norm2();
                    // v is the pair energy, fscal = -(dv/dr) / r
                    double v = 0, fscal = 0;
                    if (qq != 0 && ewald)
                    {
                        // The reciprocal sum holds every pair. Within the cut-off the kernels
                        // remove it for an excluded pair, and add the real-space part for the
                        // others; beyond the cut-off they do nothing.
                        if (r2 >= rc2)
                        {
                            const double r   = std::sqrt(r2);
                            const double erf = std::erf(beta * r);
                            v                = -qq * erf / r;
                            fscal = -qq * (erf / r - twoBetaOverSqrtPi * std::exp(-beta * beta * r2)) / r2;
                        }
                        else if (!excluded)
                        {
                            const double r = std::sqrt(r2);
                            v              = -qq * (1 / r - shift);
                            fscal          = -qq / (r * r2);
                        }
                    }
                    else if (qq != 0 && r2 < rc2)
                    {
                        // Reaction-field: within the cut-off the kernels add k_rf r^2 - c_rf to
                        // every pair, and 1/r to the pairs that are not excluded.
                        v     = -qq * (krf * r2 - crf);
                        fscal = 2 * qq * krf;
                        if (!excluded)
                        {
                            const double r = std::sqrt(r2);
                            v -= qq / r;
                            fscal -= qq / (r * r2);
                        }
                    }
                    double vLJ = 0, fscalLJ = 0;
                    if (haveLJ && !excluded && r2 < rvdw2)
                    {
                        const int t = pairs->numLJTypes * pairs->ljTypes[i] + pairs->ljTypes[j];
                        if (pairs->c6[t] != 0 || pairs->c12[t] != 0)
                        {
                            ljCorrection(pairs->c6[t], pairs->c12[t], r2, &vLJ, &fscalLJ);
                        }
                    }
                    if (v == 0 && fscal == 0 && vLJ == 0 && fscalLJ == 0)
                    {
                        continue;
                    }
                    const DVec f = (fscal + fscalLJ) * dx;
                    local.energy += v;
                    local.ljEnergy += vLJ;
                    local.groupPairEnergies[GID(group(i), group(j), numEnergyGroups)] += v;
                    local.ljGroupPairEnergies[GID(group(i), group(j), numEnergyGroups)] += vLJ;
                    for (int d = 0; d < DIM; d++)
                    {
                        local.forces[i][d] += f[d];
                        local.forces[j][d] -= f[d];
                        for (int e = 0; e < DIM; e++)
                        {
                            local.virial[d][e] -= 0.5 * dx[d] * f[e];
                        }
                    }
                    local.numPairs++;
                }
            }
        }
        GMX_CATCH_ALL_AND_EXIT_WITH_FATAL_ERROR
    }
    for (const auto& local : perThread)
    {
        result.energy += local.energy;
        result.ljEnergy += local.ljEnergy;
        result.numPairs += local.numPairs;
        for (size_t g = 0; g < local.groupPairEnergies.size(); g++)
        {
            result.groupPairEnergies[g] += local.groupPairEnergies[g];
            result.ljGroupPairEnergies[g] += local.ljGroupPairEnergies[g];
        }
        for (int i = 0; i < n; i++)
        {
            for (int d = 0; d < DIM; d++)
            {
                result.forces[i][d] += local.forces[i][d];
            }
        }
        for (int d = 0; d < DIM; d++)
        {
            for (int e = 0; e < DIM; e++)
            {
                result.virial[d][e] += local.virial[d][e];
            }
        }
    }
    return result;
}

EmbeddedCoulombCorrectionProvider::EmbeddedCoulombCorrectionProvider(const LocalAtomSet& atoms,
                                                                     std::vector<real>   charges,
                                                                     std::vector<int> energyGroups,
                                                                     int            numEnergyGroups,
                                                                     PbcType        pbcType,
                                                                     const MpiComm& mpiComm,
                                                                     std::vector<int> sites,
                                                                     EmbeddedPairInteractions pairs) :
    atoms_(atoms),
    charges_(std::move(charges)),
    energyGroups_(std::move(energyGroups)),
    numEnergyGroups_(numEnergyGroups),
    sites_(std::move(sites)),
    pairs_(std::move(pairs)),
    pbcType_(pbcType),
    mpiComm_(mpiComm),
    positions_(3 * charges_.size())
{
}

void EmbeddedCoulombCorrectionProvider::calculateForces(const ForceProviderInput& input,
                                                        ForceProviderOutput*      output)
{
    GMX_RELEASE_ASSERT(input.interactionConst_ != nullptr,
                       "The embedded Coulomb correction needs the interaction constants");

    std::fill(positions_.begin(), positions_.end(), 0.0);
    const auto local      = atoms_.localIndex();
    const auto collective = atoms_.collectiveIndex();
    for (size_t k = 0; k < atoms_.numAtomsLocal(); k++)
    {
        for (int d = 0; d < DIM; d++)
        {
            positions_[3 * collective[k] + d] = input.x_[local[k]][d];
        }
    }
    if (mpiComm_.isParallel())
    {
        mpiComm_.sumReduce(positions_);
    }
    std::vector<RVec> x(charges_.size());
    for (size_t i = 0; i < x.size(); i++)
    {
        x[i] = { real(positions_[3 * i]), real(positions_[3 * i + 1]), real(positions_[3 * i + 2]) };
    }

    t_pbc pbc;
    set_pbc(&pbc, pbcType_, input.box_);
    const auto correction =
            computeEmbeddedCoulombCorrection(x,
                                             charges_,
                                             pbc,
                                             *input.interactionConst_,
                                             energyGroups_,
                                             numEnergyGroups_,
                                             sites_,
                                             gmx_omp_nthreads_get(ModuleMultiThread::Default),
                                             pairs_.exclusions.empty() ? nullptr : &pairs_);

    auto force = output->forceWithVirial_.force_;
    for (size_t k = 0; k < atoms_.numAtomsLocal(); k++)
    {
        force[local[k]] += correction.forces[collective[k]];
    }
    if (mpiComm_.isMainRank())
    {
        auto& coulombSR = output->enerd_.grpp.energyGroupPairTerms[NonBondedEnergyTerms::CoulombSR];
        auto& ljSR      = output->enerd_.grpp.energyGroupPairTerms[NonBondedEnergyTerms::LJSR];
        for (size_t g = 0; g < correction.groupPairEnergies.size(); g++)
        {
            coulombSR[g] += correction.groupPairEnergies[g];
            ljSR[g] += correction.ljGroupPairEnergies[g];
        }
        output->forceWithVirial_.addVirialContribution(correction.virial);
    }
}

} // namespace gmx
