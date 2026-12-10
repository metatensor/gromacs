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
 * Tests for the correction of the Coulomb interaction between embedded atoms.
 *
 * \author Eric Boittier <eric.boittier@epfl.ch>
 * \ingroup module_applied_forces
 */
#include "gmxpre.h"

#include "gromacs/applied_forces/metatomic/embedded_coulomb_correction.h"

#include <cmath>

#include <vector>

#include <gtest/gtest.h>

#include "gromacs/ewald/ewald_utils.h"
#include "gromacs/math/units.h"
#include "gromacs/mdtypes/group.h"
#include "gromacs/mdtypes/interaction_const.h"
#include "gromacs/mdtypes/md_enums.h"
#include "gromacs/pbcutil/pbc.h"

namespace gmx
{
namespace test
{
namespace
{

constexpr real c_cutoff = 0.8;
constexpr real c_box    = 3.0;

interaction_const_t pmeConstants()
{
    interaction_const_t ic;
    ic.coulomb.type       = CoulombInteractionType::Pme;
    ic.coulomb.cutoff     = c_cutoff;
    ic.coulomb.ewaldCoeff = calc_ewaldcoeff_q(c_cutoff, 1e-5);
    ic.coulomb.epsfac     = c_one4PiEps0;
    return ic;
}

interaction_const_t reactionFieldConstants()
{
    interaction_const_t ic;
    ic.coulomb.type                     = CoulombInteractionType::RF;
    ic.coulomb.cutoff                   = c_cutoff;
    ic.coulomb.epsfac                   = c_one4PiEps0;
    ic.coulomb.reactionFieldCoefficient = 0.4;
    ic.coulomb.reactionFieldShift       = 1 / c_cutoff + 0.4 * c_cutoff * c_cutoff;
    return ic;
}

t_pbc cubicPbc()
{
    matrix box = { { c_box, 0, 0 }, { 0, c_box, 0 }, { 0, 0, c_box } };
    t_pbc  pbc;
    set_pbc(&pbc, PbcType::Xyz, box);
    return pbc;
}

//! Energy of a pair at distance \p r along x.
double pairEnergy(real r, const interaction_const_t& ic)
{
    const std::vector<RVec> x = { { 1, 1, 1 }, { 1 + r, 1, 1 } };
    const std::vector<real> q = { 0.4, -0.3 };
    return computeEmbeddedCoulombCorrection(x, q, cubicPbc(), ic).energy;
}

TEST(EmbeddedCoulombCorrection, EwaldRemovesReciprocalPairBeyondCutoffOnly)
{
    const auto   ic   = pmeConstants();
    const double qq   = c_one4PiEps0 * 0.4 * -0.3;
    const double beta = ic.coulomb.ewaldCoeff;
    EXPECT_EQ(pairEnergy(0.5, ic), 0);
    for (const double r : { 0.8001, 1.2 })
    {
        EXPECT_NEAR(pairEnergy(r, ic), -qq * std::erf(beta * r) / r, 1e-4) << "r = " << r;
    }
}

TEST(EmbeddedCoulombCorrection, ReactionFieldRemovesExclusionTermWithinCutoffOnly)
{
    const auto   ic  = reactionFieldConstants();
    const double qq  = c_one4PiEps0 * 0.4 * -0.3;
    const double krf = ic.coulomb.reactionFieldCoefficient;
    const double crf = ic.coulomb.reactionFieldShift;
    EXPECT_NEAR(pairEnergy(0.5, ic), -qq * (krf * 0.25 - crf), 1e-4);
    EXPECT_EQ(pairEnergy(1.2, ic), 0);
}

TEST(EmbeddedCoulombCorrection, CompletesKernelExclusionContinuously)
{
    // The kernels remove -qq erf(beta r)/r (Ewald) or add qq (k_rf r^2 - c_rf)
    // (reaction-field) for excluded pairs within the cut-off; with the
    // correction, the total over the cut-off is continuous.
    const double qq        = c_one4PiEps0 * 0.4 * -0.3;
    const auto   pme       = pmeConstants();
    const double beta      = pme.coulomb.ewaldCoeff;
    const auto   kernelPme = [&](double r)
    { return r < c_cutoff ? -qq * std::erf(beta * r) / r : 0.0; };
    const auto rf       = reactionFieldConstants();
    const auto kernelRf = [&](double r)
    {
        return r < c_cutoff ? qq * (rf.coulomb.reactionFieldCoefficient * r * r - rf.coulomb.reactionFieldShift)
                            : 0.0;
    };
    for (const real r : { c_cutoff - real(1e-4), c_cutoff + real(1e-4) })
    {
        EXPECT_NEAR(kernelPme(r) + pairEnergy(r, pme), -qq * std::erf(beta * c_cutoff) / c_cutoff, 0.02)
                << "r = " << r;
        EXPECT_NEAR(kernelRf(r) + pairEnergy(r, rf), 0, 1e-4) << "r = " << r;
    }
}

TEST(EmbeddedCoulombCorrection, ForcesAndVirialMatchFiniteDifferences)
{
    // Three atoms, one pair across the periodic boundary and beyond the cut-off.
    const std::vector<RVec> x0  = { { 0.2, 1.0, 1.1 }, { 2.7, 1.3, 0.9 }, { 1.4, 1.6, 1.4 } };
    const std::vector<real> q   = { 0.4, -0.3, 0.25 };
    const t_pbc             pbc = cubicPbc();
    for (const auto& ic : { pmeConstants(), reactionFieldConstants() })
    {
        const auto result = computeEmbeddedCoulombCorrection(x0, q, pbc, ic);
        EXPECT_GT(result.numPairs, 0);
        const double h                = 1e-3;
        double       virial[DIM][DIM] = { { 0 } };
        for (int i = 0; i < 3; i++)
        {
            for (int d = 0; d < DIM; d++)
            {
                auto plus = x0, minus = x0;
                plus[i][d] += h;
                minus[i][d] -= h;
                const double fd = -(computeEmbeddedCoulombCorrection(plus, q, pbc, ic).energy
                                    - computeEmbeddedCoulombCorrection(minus, q, pbc, ic).energy)
                                  / (2 * h);
                EXPECT_NEAR(result.forces[i][d], fd, 0.05 + 1e-3 * std::abs(fd))
                        << "atom " << i << " dim " << d;
            }
        }
        // -0.5 sum_pairs dx (x) f, with the minimum-image dx
        for (int i = 0; i < 3; i++)
        {
            for (int j = i + 1; j < 3; j++)
            {
                const std::vector<RVec> pair  = { x0[i], x0[j] };
                const std::vector<real> qPair = { q[i], q[j] };
                const auto f = computeEmbeddedCoulombCorrection(pair, qPair, pbc, ic).forces[0];
                RVec       dx;
                pbc_dx_aiuc(&pbc, x0[i], x0[j], dx);
                for (int d = 0; d < DIM; d++)
                {
                    for (int e = 0; e < DIM; e++)
                    {
                        virial[d][e] -= 0.5 * dx[d] * f[e];
                    }
                }
            }
        }
        for (int d = 0; d < DIM; d++)
        {
            for (int e = 0; e < DIM; e++)
            {
                EXPECT_NEAR(result.virial[d][e], virial[d][e], 1e-3);
            }
        }
    }
}

constexpr real c_vdwCutoff = 0.7;

//! Two Lennard-Jones types, alternating over the atoms; \p exclusions as in EmbeddedPairInteractions.
EmbeddedPairInteractions pairInteractions(std::vector<std::vector<int>> exclusions)
{
    EmbeddedPairInteractions pairs;
    for (size_t i = 0; i < exclusions.size(); i++)
    {
        pairs.ljTypes.push_back(i % 2);
    }
    pairs.exclusions = std::move(exclusions);
    pairs.numLJTypes = 2;
    pairs.c6         = { 2.3e-3, 4e-4, 4e-4, 9e-5 };
    pairs.c12        = { 2.6e-6, 2e-7, 2e-7, 3e-8 };
    return pairs;
}

//! PME with a potential shift or reaction-field, and cut-off Lennard-Jones with \p modifier.
interaction_const_t withLennardJones(bool pme, InteractionModifiers modifier)
{
    interaction_const_t ic = pme ? pmeConstants() : reactionFieldConstants();
    if (pme)
    {
        ic.coulomb.modifier   = InteractionModifiers::PotShift;
        ic.coulomb.ewaldShift = std::erfc(ic.coulomb.ewaldCoeff * c_cutoff) / c_cutoff;
    }
    ic.vdw.type           = VanDerWaalsType::Cut;
    ic.vdw.modifier       = modifier;
    ic.vdw.cutoff         = c_vdwCutoff;
    ic.vdw.switchDistance = 0.5;
    const double d        = c_vdwCutoff - ic.vdw.switchDistance;
    switch (modifier)
    {
        case InteractionModifiers::PotShift:
            ic.vdw.dispersionShift.cpot = -std::pow(c_vdwCutoff, -6);
            ic.vdw.repulsionShift.cpot  = -std::pow(c_vdwCutoff, -12);
            break;
        case InteractionModifiers::ForceSwitch:
            // any constants give a potential that is the integral of the force
            ic.vdw.dispersionShift = { -30, 60, -70 };
            ic.vdw.repulsionShift  = { -900, 2000, -5000 };
            break;
        case InteractionModifiers::PotSwitch:
            ic.vdw.switchConstants = { real(-10 / (d * d * d)),
                                       real(15 / (d * d * d * d)),
                                       real(-6 / (d * d * d * d * d)) };
            break;
        default: break;
    }
    return ic;
}

TEST(EmbeddedCoulombCorrection, RemovesTheFullInteractionOfAPairThatIsNotExcluded)
{
    const double qq = c_one4PiEps0 * 0.4 * -0.3;
    const double c6 = 4e-4, c12 = 2e-7;
    const auto   notExcluded = pairInteractions({ {}, {} });
    const auto   pair        = [&](real r, const interaction_const_t& ic)
    {
        const std::vector<RVec> x = { { 1, 1, 1 }, { 1 + r, 1, 1 } };
        const std::vector<real> q = { 0.4, -0.3 };
        return computeEmbeddedCoulombCorrection(x, q, cubicPbc(), ic, {}, 1, {}, 1, &notExcluded);
    };
    const auto lj = [&](double r)
    {
        return c12 * (std::pow(r, -12) - std::pow(c_vdwCutoff, -12))
               - c6 * (std::pow(r, -6) - std::pow(c_vdwCutoff, -6));
    };

    // Ewald: the real-space pair and the reciprocal pair within the cut-off, the latter beyond
    const auto   pme   = withLennardJones(true, InteractionModifiers::PotShift);
    const double beta  = pme.coulomb.ewaldCoeff;
    const double shift = pme.coulomb.ewaldShift;
    EXPECT_NEAR(pair(0.5, pme).energy, -qq * (1 / 0.5 - shift), 1e-4);
    EXPECT_NEAR(pair(0.5, pme).ljEnergy, -lj(0.5), 1e-6);
    // between rvdw and rcoulomb
    EXPECT_NEAR(pair(0.75, pme).energy, -qq * (1 / 0.75 - shift), 1e-4);
    EXPECT_EQ(pair(0.75, pme).ljEnergy, 0);
    EXPECT_NEAR(pair(1.2, pme).energy, -qq * std::erf(beta * 1.2) / 1.2, 1e-4);
    EXPECT_EQ(pair(1.2, pme).ljEnergy, 0);

    // Reaction-field: the whole pair within the cut-off, nothing beyond
    const auto   rf  = withLennardJones(false, InteractionModifiers::PotShift);
    const double krf = rf.coulomb.reactionFieldCoefficient;
    const double crf = rf.coulomb.reactionFieldShift;
    EXPECT_NEAR(pair(0.5, rf).energy, -qq * (1 / 0.5 + krf * 0.25 - crf), 1e-4);
    EXPECT_NEAR(pair(0.5, rf).ljEnergy, -lj(0.5), 1e-6);
    EXPECT_EQ(pair(1.2, rf).energy, 0);

    // a pair the topology excludes is corrected as without the pair interactions
    const auto excluded = pairInteractions({ { 1 }, {} });
    for (const real r : { 0.5, 1.2 })
    {
        const std::vector<RVec> x = { { 1, 1, 1 }, { 1 + r, 1, 1 } };
        const std::vector<real> q = { 0.4, -0.3 };
        const auto              result =
                computeEmbeddedCoulombCorrection(x, q, cubicPbc(), pme, {}, 1, {}, 1, &excluded);
        EXPECT_EQ(result.energy, pairEnergy(r, pme)) << "r = " << r;
        EXPECT_EQ(result.ljEnergy, 0);
    }
}

TEST(EmbeddedCoulombCorrection, APairMissingFromThePairListCostsOnlyItsRealSpacePartAtTheCutoff)
{
    // A pair that enters the cut-off between two pair searches is not in the pair list, so
    // the kernels compute nothing for it while the correction is applied. What is left of
    // the classical pair is then the error of that step: the reciprocal pair plus the
    // correction. For a pair that is not excluded this is the real-space interaction at the
    // cut-off, which the Verlet buffer is sized for; for an excluded pair it would be the
    // whole reciprocal pair, which is why the embedded atoms are not excluded from each other.
    const double            qq          = c_one4PiEps0 * 0.4 * -0.3;
    const auto              pme         = withLennardJones(true, InteractionModifiers::PotShift);
    const double            r           = c_cutoff - 1e-3;
    const double            reciprocal  = qq * std::erf(pme.coulomb.ewaldCoeff * r) / r;
    const auto              notExcluded = pairInteractions({ {}, {} });
    const std::vector<RVec> x           = { { 1, 1, 1 }, { real(1 + r), 1, 1 } };
    const std::vector<real> q           = { 0.4, -0.3 };
    const auto              result =
            computeEmbeddedCoulombCorrection(x, q, cubicPbc(), pme, {}, 1, {}, 1, &notExcluded);
    EXPECT_NEAR(reciprocal + result.energy, 0, 1e-3);
    EXPECT_GT(std::abs(reciprocal + pairEnergy(r, pme)), 10);
}

TEST(EmbeddedCoulombCorrection, ForcesOfPairsThatAreNotExcludedMatchFiniteDifferences)
{
    // Four atoms, 0-1 excluded; pairs within rvdw, between rvdw and rcoulomb, in the switching
    // range and, across the periodic boundary, beyond the cut-off.
    const std::vector<RVec> x0 = { { 0.2, 1.0, 1.1 }, { 0.55, 1.2, 1.0 }, { 2.7, 1.3, 0.9 }, { 0.5, 1.55, 1.3 } };
    const std::vector<real> q      = { 0.4, -0.3, 0.25, -0.2 };
    const auto              pairs  = pairInteractions({ { 1 }, {}, {}, {} });
    const t_pbc             pbc    = cubicPbc();
    const auto              energy = [&](const std::vector<RVec>& x, const interaction_const_t& ic)
    {
        const auto result = computeEmbeddedCoulombCorrection(x, q, pbc, ic, {}, 1, {}, 1, &pairs);
        return result.energy + result.ljEnergy;
    };
    for (const bool pme : { true, false })
    {
        for (const auto modifier : { InteractionModifiers::None,
                                     InteractionModifiers::PotShift,
                                     InteractionModifiers::ForceSwitch,
                                     InteractionModifiers::PotSwitch })
        {
            SCOPED_TRACE(enumValueToString(modifier));
            const auto ic = withLennardJones(pme, modifier);
            const auto result = computeEmbeddedCoulombCorrection(x0, q, pbc, ic, {}, 1, {}, 1, &pairs);
            EXPECT_NE(result.ljEnergy, 0);
            const double h = 1e-3;
            for (size_t i = 0; i < x0.size(); i++)
            {
                for (int d = 0; d < DIM; d++)
                {
                    auto plus = x0, minus = x0;
                    plus[i][d] += h;
                    minus[i][d] -= h;
                    const double fd = -(energy(plus, ic) - energy(minus, ic)) / (2 * h);
                    EXPECT_NEAR(result.forces[i][d], fd, 0.05 + 1e-3 * std::abs(fd))
                            << "atom " << i << " dim " << d;
                }
            }
        }
    }
}

TEST(EmbeddedCoulombCorrection, SplitsEnergyOverEnergyGroups)
{
    const std::vector<RVec> x      = { { 0.2, 1, 1 }, { 1.2, 1, 1 }, { 2.2, 1, 1 } };
    const std::vector<real> q      = { 0.4, -0.3, 0.25 };
    const std::vector<int>  groups = { 0, 1, 1 };
    const auto result = computeEmbeddedCoulombCorrection(x, q, cubicPbc(), pmeConstants(), groups, 2);
    ASSERT_EQ(result.groupPairEnergies.size(), 4U);
    double total = 0;
    for (const double e : result.groupPairEnergies)
    {
        total += e;
    }
    EXPECT_NEAR(total, result.energy, 1e-6);
    EXPECT_NE(result.groupPairEnergies[GID(0, 1, 2)], 0);
    EXPECT_NE(result.groupPairEnergies[GID(1, 1, 2)], 0);
    EXPECT_EQ(result.groupPairEnergies[GID(0, 0, 2)], 0);
}

TEST(EmbeddedCoulombCorrection, SameResultOnSeveralThreadsAndOnlyWithinSites)
{
    // 60 charged atoms spread over the box, in two sites. Without OpenMP, or when the runtime
    // gives fewer threads than asked for, a single thread does all pairs.
    std::vector<RVec> x;
    std::vector<real> q;
    std::vector<int>  sites;
    for (int i = 0; i < 60; i++)
    {
        x.push_back({ real(0.1 + 0.037 * i),
                      real(0.2 + std::fmod(0.61 * i, c_box - 0.4)),
                      real(0.3 + std::fmod(0.29 * i, c_box - 0.6)) });
        q.push_back(real(0.1 * ((i % 5) - 2)));
        sites.push_back(i % 2);
    }
    for (const auto& ic : { pmeConstants(), reactionFieldConstants() })
    {
        const auto serial = computeEmbeddedCoulombCorrection(x, q, cubicPbc(), ic, {}, 1, sites, 1);
        const auto threaded = computeEmbeddedCoulombCorrection(x, q, cubicPbc(), ic, {}, 1, sites, 4);
        EXPECT_GT(serial.numPairs, 0);
        EXPECT_EQ(serial.numPairs, threaded.numPairs);
        EXPECT_NEAR(serial.energy, threaded.energy, 1e-9 * std::abs(serial.energy) + 1e-12);
        for (size_t i = 0; i < x.size(); i++)
        {
            for (int d = 0; d < DIM; d++)
            {
                EXPECT_NEAR(serial.forces[i][d], threaded.forces[i][d], 1e-4);
            }
        }
        // the pairs between the sites are left alone: all pairs give more, and the sum of the
        // sites alone gives the same
        const auto allPairs = computeEmbeddedCoulombCorrection(x, q, cubicPbc(), ic, {}, 1, {}, 4);
        EXPECT_GT(allPairs.numPairs, serial.numPairs);
        double sumOfSites = 0;
        for (const int site : { 0, 1 })
        {
            std::vector<RVec> siteX;
            std::vector<real> siteQ;
            for (size_t i = 0; i < x.size(); i++)
            {
                if (sites[i] == site)
                {
                    siteX.push_back(x[i]);
                    siteQ.push_back(q[i]);
                }
            }
            sumOfSites += computeEmbeddedCoulombCorrection(siteX, siteQ, cubicPbc(), ic).energy;
        }
        EXPECT_NEAR(serial.energy, sumOfSites, 1e-6 * std::abs(sumOfSites) + 1e-9);
    }
}

} // namespace
} // namespace test
} // namespace gmx
