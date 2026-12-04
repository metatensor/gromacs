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
 * derived work must not be called official GROMACS. Details are found
 * in the README & COPYING files - if they are missing, get the
 * official version at https://www.gromacs.org.
 *
 * To help us fund GROMACS development, we humbly ask that you cite
 * the research papers on the package. Check out https://www.gromacs.org.
 */
/*! \internal \file
 * \brief
 * Tests of the MetatomicForceProvider with domain decomposition over two ranks
 *
 * \author Eric Boittier <eric.boittier@epfl.ch>
 * \ingroup module_applied_forces
 */
#include "gmxpre.h"

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "gromacs/applied_forces/metatomic/metatomic_forceprovider.h"
#include "gromacs/applied_forces/metatomic/metatomic_options.h"
#include "gromacs/domdec/localatomset.h"
#include "gromacs/domdec/localatomsetmanager.h"
#include "gromacs/mdrunutility/mdmodulesnotifiers.h"
#include "gromacs/mdtypes/enerdata.h"
#include "gromacs/mdtypes/forceoutput.h"
#include "gromacs/mdtypes/iforceprovider.h"
#include "gromacs/pbcutil/pbc.h"
#include "gromacs/topology/atoms.h"
#include "gromacs/utility/gmxmpi.h"
#include "gromacs/utility/logger.h"
#include "gromacs/utility/loggerbuilder.h"
#include "gromacs/utility/mpicomm.h"
#include "gromacs/utility/stringstream.h"
#include "gromacs/utility/vec.h"

#include "testutils/mpitest.h"
#include "testutils/testasserts.h"

#include "testmodel.h"

namespace gmx
{
namespace test
{
namespace
{

using ::testing::HasSubstr;

//! What one evaluation of the force provider gave on this rank.
struct Evaluation
{
    //! The warnings of the main rank
    std::string warnings;
    //! The energy of the home atoms of this rank
    double energy;
    //! The forces on the home atoms of this rank
    std::vector<RVec> forces;
    //! The virial of this rank
    matrix virial;
};

/*! \brief Evaluate the recorder model once on the argon atoms at \p positions.
 *
 * \p homeAtoms are the global indices of the atoms on this rank, \p modelOptions the
 * options of the recorder model, and the uncertainty threshold is 10 kJ/mol.
 */
Evaluation evaluate(const MpiComm&           mpiComm,
                    const std::vector<RVec>& positions,
                    const std::vector<int>&  homeAtoms,
                    const std::string&       modelOptions)
{
    const int           numAtoms = static_cast<int>(positions.size());
    MetatomicOptions    options;
    LocalAtomSetManager atomSets;
    init_t_atoms(&options.params_.atoms_, numAtoms, false);
    for (int atom = 0; atom < numAtoms; ++atom)
    {
        options.params_.atoms_.atom[atom].atomnumber = 18;
        options.params_.mtaIndices_.push_back(atom);
    }
    options.params_.active               = true;
    options.params_.modelPath_           = "gromacs-test-recorder-model";
    options.params_.modelOptions         = modelOptions;
    options.params_.uncertaintyThreshold = "10";
    options.params_.checkConsistency     = true;
    options.params_.numAtoms_            = numAtoms;
    options.params_.mtaAtoms_            = std::make_unique<LocalAtomSet>(
            atomSets.add(ArrayRef<const Index>(options.params_.mtaIndices_)));
    options.params_.pbcType_ = std::make_unique<PbcType>(PbcType::Xyz);

    // as in mdrun, only the main rank logs
    StringOutputStream warnings;
    LoggerBuilder      builder;
    if (mpiComm.rank() == 0)
    {
        builder.addTargetStream(MDLogger::LogLevel::Warning, &warnings);
    }
    const LoggerOwner logger = builder.build();

    Evaluation evaluation;
    {
        MetatomicForceProvider provider(options, logger.logger(), mpiComm);

        const matrix      box = { { 3, 0, 0 }, { 0, 3, 0 }, { 0, 0, 3 } };
        std::vector<RVec> x;
        for (int atom : homeAtoms)
        {
            x.push_back(positions[atom]);
        }
        provider.gatherAtomNumbersIndices(MDModulesAtomsRedistributedSignal(
                box, x, {}, {}, mpiComm.isParallel() ? std::optional(ArrayRef<const int>(homeAtoms)) : std::nullopt));

        evaluation.forces.assign(x.size(), RVec(0, 0, 0));
        ForceWithVirial     forceWithVirial(evaluation.forces, true);
        gmx_enerdata_t      enerd(1, nullptr);
        ForceProviderOutput output(&forceWithVirial, &enerd);
        provider.calculateForces(
                ForceProviderInput(x, static_cast<int>(x.size()), {}, {}, 0.0, 0, box, mpiComm, nullptr),
                &output);
        evaluation.energy = enerd.term[InteractionFunction::MetatomicPotentialEnergy];
        copy_mat(forceWithVirial.getVirial(), evaluation.virial);
    }
    done_atom(&options.params_.atoms_);
    evaluation.warnings = warnings.toString();
    return evaluation;
}

//! Two argon atoms far apart, each with an energy uncertainty of 12 kJ/mol or more.
const std::vector<RVec> c_farApart = { RVec(0.5, 0.5, 0.5), RVec(2, 2, 2) };

TEST(MetatomicForceProviderMpi, CountsAtomsAboveTheUncertaintyThresholdOnAllRanks)
{
    GMX_MPI_TEST(RequireRankCount<2>);
    ASSERT_TRUE(registerRecorderPlugin());
    const MpiComm mpiComm(MPI_COMM_WORLD);
    // one atom on each rank
    const auto evaluation = evaluate(mpiComm, c_farApart, { mpiComm.rank() }, R"(uncertainty="12")");
    if (mpiComm.rank() == 0)
    {
        EXPECT_THAT(evaluation.warnings, HasSubstr("uncertainty on atomic energies for 2 atoms is larger"));
    }
}

TEST(MetatomicForceProviderMpi, CountsUncertaintiesWithARankWithoutAtoms)
{
    GMX_MPI_TEST(RequireRankCount<2>);
    ASSERT_TRUE(registerRecorderPlugin());
    const MpiComm mpiComm(MPI_COMM_WORLD);
    // both atoms on rank 1: rank 0 evaluates nothing but logs the count of rank 1
    const auto evaluation = evaluate(mpiComm,
                                     c_farApart,
                                     mpiComm.rank() == 1 ? std::vector<int>{ 0, 1 } : std::vector<int>{},
                                     R"(uncertainty="12")");
    if (mpiComm.rank() == 0)
    {
        EXPECT_THAT(evaluation.warnings, HasSubstr("uncertainty on atomic energies for 2 atoms is larger"));
    }
}

/* A model with an energy per atom only: each rank sums the energies of its home atoms,
 * and the gradients of these energies with respect to the atoms of the other rank are
 * forces on those atoms. The two ranks together give the energy, forces and virial of
 * one rank.
 */
TEST(MetatomicForceProviderMpi, SumsTheEnergyPerAtomOverRanks)
{
    GMX_MPI_TEST(RequireRankCount<2>);
    ASSERT_TRUE(registerRecorderPlugin());
    const MpiComm mpiComm(MPI_COMM_WORLD);
    // within 2 nm of each other, so that every rank sees all atoms
    const std::vector<RVec> positions = {
        RVec(0.5, 0.5, 0.5), RVec(0.9, 0.6, 0.5), RVec(1.6, 0.7, 0.6), RVec(2.1, 0.5, 0.4)
    };
    const std::string modelOptions = R"(sample_kinds="atom_energy" interaction_range="2")";

    const auto reference =
            evaluate(MpiComm(MpiComm::SingleRank{}), positions, { 0, 1, 2, 3 }, modelOptions);
    const std::vector<int> homeAtoms =
            mpiComm.rank() == 0 ? std::vector<int>{ 0, 1 } : std::vector<int>{ 2, 3 };
    const auto parallel = evaluate(mpiComm, positions, homeAtoms, modelOptions);

    double energy = parallel.energy;
    mpiComm.sumReduce(1, &energy);
    EXPECT_REAL_EQ_TOL(reference.energy, energy, relativeToleranceAsFloatingPoint(reference.energy, 1e-6));
    for (size_t k = 0; k < homeAtoms.size(); ++k)
    {
        for (int d = 0; d < DIM; ++d)
        {
            EXPECT_REAL_EQ_TOL(reference.forces[homeAtoms[k]][d],
                               parallel.forces[k][d],
                               relativeToleranceAsFloatingPoint(10, 1e-6))
                    << "atom " << homeAtoms[k] << ", dimension " << d;
        }
    }
    matrix virial;
    copy_mat(parallel.virial, virial);
    mpiComm.sumReduce(DIM * DIM, virial[0]);
    for (int a = 0; a < DIM; ++a)
    {
        for (int b = 0; b < DIM; ++b)
        {
            EXPECT_REAL_EQ_TOL(reference.virial[a][b], virial[a][b], relativeToleranceAsFloatingPoint(10, 1e-6))
                    << "virial " << a << ", " << b;
        }
    }
}

} // namespace
} // namespace test
} // namespace gmx
