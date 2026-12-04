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
 * Tests that mdrun evaluates the Lennard-Jones model of metatomic-core, and that the
 * energy and forces agree across domain-decomposition ranks.
 *
 * \ingroup module_mdrun_integration_tests
 */
#include "gmxpre.h"

#include "config.h"

#include <cmath>

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <optional>
#include <ostream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "gromacs/pbcutil/pbc.h"
#include "gromacs/topology/ifunc.h"
#include "gromacs/trajectory/energyframe.h"
#include "gromacs/utility/arrayref.h"
#include "gromacs/utility/basedefinitions.h"
#include "gromacs/utility/stringutil.h"
#include "gromacs/utility/vectypes.h"

#include "testutils/cmdlinetest.h"
#include "testutils/mpitest.h"
#include "testutils/simulationdatabase.h"
#include "testutils/testasserts.h"
#include "testutils/testfilemanager.h"
#include "testutils/trajectoryreader.h"

#include "programs/mdrun/mdrun_main.h"

#include "energycomparison.h"
#include "energyreader.h"
#include "moduletest.h"
#include "simulatorcomparison.h"
#include "trajectorycomparison.h"

namespace gmx
{
namespace test
{
namespace
{

//! Lennard-Jones parameters of the model, in kJ/mol and nm.
constexpr double c_epsilon = 0.978638;
constexpr double c_sigma   = 0.3401;

/*! \brief Relative tolerance for the analytic comparison.
 *
 * The reference is computed in double precision and mdrun stores the
 * model output after casting it to \c real. An absolute floor of 1e-4
 * (the tolerance times this magnitude) still rejects a missing shift,
 * which is about 0.01 kJ/mol on every pair inside the cutoff.
 */
constexpr double c_analyticMagnitude = 1.0;
constexpr double c_analyticRelative  = 1.0e-4;

//! Single-precision tolerances used when two mdrun ranks are compared.
constexpr double c_energyMagnitude = 10.0;
constexpr double c_energyRelative  = 5.0e-5;
constexpr double c_forceMagnitude  = 100.0;
constexpr double c_forceRelative   = 5.0e-5;

/*! \brief An argon system for the model.
 *
 * The model cutoff and rlist must stay within the limit GROMACS sets for the box
 * (max_cutoff2 in pbc.cpp), which is 1.0 nm in the skewed box.
 */
struct ArgonCase
{
    //! Name of the case, used for the test name.
    std::string name;
    //! Model cutoff, in nm.
    double cutoff;
    //! rlist, which bounds the size of the domains, in nm.
    double rlist;
    //! Box vectors as rows, for the generated case, in nm.
    std::optional<std::array<std::array<double, 3>, 3>> skewedBox;
};

void PrintTo(const ArgonCase& argon, std::ostream* os)
{
    *os << argon.name;
}

/*! \brief 64 argon atoms in a skewed cell, on a 4x4x4 lattice of the box vectors.
 *
 * Each atom moves by up to 0.07 nm from its lattice site, so that 39 pairs come within
 * the 0.45 nm cutoff, none closer than 1e-3 nm to it.
 */
std::string skewedArgonGro(const std::array<std::array<double, 3>, 3>& box)
{
    std::string gro  = "Argon in a skewed cell\n64\n";
    int         atom = 0;
    for (int i = 0; i < 4; ++i)
    {
        for (int j = 0; j < 4; ++j)
        {
            for (int k = 0; k < 4; ++k)
            {
                ++atom;
                std::array<double, 3> x;
                for (int d = 0; d < DIM; ++d)
                {
                    x[d] = ((i + 0.5) * box[XX][d] + (j + 0.5) * box[YY][d] + (k + 0.5) * box[ZZ][d]) / 4
                           + 0.07 * std::sin(1.3 * i + 2.1 * j + 3.7 * k + 1.9 * d);
                }
                gro += formatString("%5dAR      AR%5d%8.3f%8.3f%8.3f\n", atom, atom, x[XX], x[YY], x[ZZ]);
            }
        }
    }
    return gro
           + formatString("%10.5f%10.5f%10.5f%10.5f%10.5f%10.5f%10.5f%10.5f%10.5f\n",
                          box[XX][XX],
                          box[YY][YY],
                          box[ZZ][ZZ],
                          box[XX][YY],
                          box[XX][ZZ],
                          box[YY][XX],
                          box[YY][ZZ],
                          box[ZZ][XX],
                          box[ZZ][YY]);
}

/*! \brief Argon topology with \p numAtoms one-atom molecules.
 *
 * Every pair is intermolecular, so the exclusions grompp adds among the atoms of the
 * metatomic group remove the classical Lennard-Jones interaction, and its energy is zero.
 */
std::string argonTopology(int numAtoms)
{
    return formatString(
            "[ defaults ]\n"
            "1 2 yes 1.0 1.0\n"
            "[ atomtypes ]\n"
            "AR 18 39.948 0.0 A %g %g\n"
            "[ moleculetype ]\n"
            "Ar 1\n"
            "[ atoms ]\n"
            "1 AR 1 AR AR 1 0.0\n"
            "[ system ]\n"
            "Argon\n"
            "[ molecules ]\n"
            "Ar %d\n",
            c_sigma,
            c_epsilon,
            numAtoms);
}

struct AnalyticLennardJones
{
    double            energy          = 0.0;
    int               numPairs        = 0;
    double            cutoffClearance = HUGE_VAL; //!< smallest |r - cutoff| over all pairs, in nm
    std::vector<RVec> forces;
};

/*! \brief Lennard-Jones energy and forces, shifted to zero at \p cutoff.
 *
 * The model of metatomic-core evaluates \c 4*epsilon*((sigma/r)^12-(sigma/r)^6)-shift
 * for each pair within the cutoff. The shift is constant, so the force on atom \c i
 * from the vector \c r_j-r_i is \c 24*epsilon*(sr6-2*sr12)/r^2 times that vector.
 */
AnalyticLennardJones analyticLennardJones(ArrayRef<const RVec> positions, const matrix box, double cutoff)
{
    t_pbc pbc;
    set_pbc(&pbc, PbcType::Xyz, box);

    const double         cr6      = std::pow(c_sigma / cutoff, 6);
    const double         shift    = 4.0 * c_epsilon * (cr6 * cr6 - cr6);
    const int            numAtoms = gmx::ssize(positions);
    std::vector<DVec>    forces(numAtoms, DVec(0.0, 0.0, 0.0));
    AnalyticLennardJones result;

    for (int i = 0; i < numAtoms; ++i)
    {
        for (int j = i + 1; j < numAtoms; ++j)
        {
            rvec dx;
            pbc_dx(&pbc, positions[j].as_vec(), positions[i].as_vec(), dx);
            const double r2 = dx[XX] * dx[XX] + dx[YY] * dx[YY] + dx[ZZ] * dx[ZZ];
            result.cutoffClearance = std::min(result.cutoffClearance, std::abs(std::sqrt(r2) - cutoff));
            // the model leaves out pairs at the cutoff
            if (r2 >= cutoff * cutoff)
            {
                continue;
            }
            const double sr2  = c_sigma * c_sigma / r2;
            const double sr6  = sr2 * sr2 * sr2;
            const double sr12 = sr6 * sr6;
            result.energy += 4.0 * c_epsilon * (sr12 - sr6) - shift;
            const double scale = 24.0 * c_epsilon * (sr6 - 2.0 * sr12) / r2;
            const DVec   forceOnI(scale * dx[XX], scale * dx[YY], scale * dx[ZZ]);
            forces[i] += forceOnI;
            forces[j] -= forceOnI;
            result.numPairs++;
        }
    }

    for (const DVec& force : forces)
    {
        result.forces.emplace_back(force[XX], force[YY], force[ZZ]);
    }
    return result;
}

//! mdrun with the Lennard-Jones model of metatomic-core, on one argon system.
class MetatomicForceProviderTest : public MdrunTestFixture, public ::testing::WithParamInterface<ArgonCase>
{
public:
    void SetUp() override
    {
        const auto plugin =
                std::filesystem::path(GMX_METATOMIC_PLUGINS_DIR) / "metatomic-lj-plugin.so";
        if (!std::filesystem::exists(plugin))
        {
            GTEST_SKIP() << plugin << " is not installed";
        }
    }

    //! Build the tpr of the system with the metatomic model switched on.
    int prepareSimulation()
    {
        const ArgonCase& argon = GetParam();
        int              numAtoms;
        if (argon.skewedBox.has_value())
        {
            runner_.groFileName_ = fileManager_.getTemporaryFilePath("skewed.gro").string();
            std::ofstream(runner_.groFileName_) << skewedArgonGro(argon.skewedBox.value());
            numAtoms = 64;
        }
        else
        {
            runner_.useGroFromDatabase("argon12");
            numAtoms = 12;
        }
        runner_.topFileName_ = fileManager_.getTemporaryFilePath("argon.top").string();
        std::ofstream(runner_.topFileName_) << argonTopology(numAtoms);

        auto mdp                       = prepareMdpFieldValues("argon12", "md", "no", "no");
        mdp["nsteps"]                  = "4";
        mdp["dt"]                      = "0.001";
        mdp["nstenergy"]               = "1";
        mdp["nstcalcenergy"]           = "1";
        mdp["nstxout"]                 = "1";
        mdp["nstvout"]                 = "0";
        mdp["nstfout"]                 = "1";
        mdp["nstlist"]                 = "1";
        mdp["comm-mode"]               = "None";
        mdp["constraints"]             = "none";
        mdp["coulombtype"]             = "Cut-off";
        mdp["rcoulomb"]                = formatString("%g", argon.cutoff);
        mdp["vdwtype"]                 = "Cut-off";
        mdp["rvdw"]                    = formatString("%g", argon.cutoff);
        mdp["rlist"]                   = formatString("%g", argon.rlist);
        mdp["verlet-buffer-tolerance"] = "-1";
        mdp["DispCorr"]                = "no";
        mdp["pbc"]                     = "xyz";
        mdp["metatomic-active"]        = "true";
        mdp["metatomic-input-group"]   = "System";
        mdp["metatomic-model"]         = "metatomic-lj-model";
        mdp["metatomic-model-options"] = formatString(
                "sigma=%g epsilon=%g cutoff=%g atomic_type=18 length_unit=nm energy_unit=kJ/mol",
                c_sigma,
                c_epsilon,
                argon.cutoff);
        runner_.useStringAsMdpFile(prepareMdpFileContents(mdp));
        return runner_.callGrompp();
    }

    //! Point the runner at a fresh set of mdrun outputs.
    void setOutputTag(const char* tag)
    {
        runner_.edrFileName_ = fileManager_.getTemporaryFilePath(std::string(tag) + ".edr").string();
        runner_.fullPrecisionTrajectoryFileName_ =
                fileManager_.getTemporaryFilePath(std::string(tag) + ".trr").string();
        runner_.logFileName_ = fileManager_.getTemporaryFilePath(std::string(tag) + ".log").string();
        runner_.groOutputFileName_ =
                fileManager_.getTemporaryFilePath(std::string(tag) + ".gro").string();
        runner_.cptOutputFileName_ =
                fileManager_.getTemporaryFilePath(std::string(tag) + ".cpt").string();
        runner_.reducedPrecisionTrajectoryFileName_ =
                fileManager_.getTemporaryFilePath(std::string(tag) + ".xtc").string();
    }

    /*! \brief Run mdrun on \p numRanks, with the domain decomposition grid \p ddGrid if set.
     *
     * \c callMdrun always appends the test binary's \c -ntmpi, so a
     * one-rank reference inside a multi-rank test has to call
     * \c gmx_mdrun directly.
     * \returns the mdrun exit code.
     */
    int runMdrun(int numRanks, const std::optional<std::array<int, 3>>& ddGrid)
    {
        CommandLine caller;
        caller.append("mdrun");
        caller.addOption("-s", runner_.tprFileName_);
        caller.addOption("-g", runner_.logFileName_);
        caller.addOption("-e", runner_.edrFileName_);
        caller.addOption("-o", runner_.fullPrecisionTrajectoryFileName_);
        caller.addOption("-x", runner_.reducedPrecisionTrajectoryFileName_);
        caller.addOption("-c", runner_.groOutputFileName_);
        caller.addOption("-cpo", runner_.cptOutputFileName_);
        caller.addOption("-nb", "cpu");
        caller.addOption("-pme", "cpu");
        caller.addOption("-npme", 0);
        caller.addOption("-dlb", "no");
#if GMX_OPENMP
        caller.addOption("-ntomp", 1);
#endif
#if GMX_THREAD_MPI
        caller.addOption("-ntmpi", numRanks);
#else
        GMX_UNUSED_VALUE(numRanks);
#endif
        if (ddGrid.has_value())
        {
            caller.append("-dd");
            for (const int cells : *ddGrid)
            {
                caller.append(std::to_string(cells).c_str());
            }
        }

        return gmx_mdrun(MdrunTestFixtureBase::s_communicator,
                         *MdrunTestFixtureBase::s_hwinfo,
                         caller.argc(),
                         caller.argv());
    }
};

TEST_P(MetatomicForceProviderTest, MatchesAnalyticLennardJones)
{
    if (getNumberOfTestMpiRanks() != 1)
    {
        GTEST_SKIP() << "The analytic comparison runs on one rank; this test has "
                     << getNumberOfTestMpiRanks() << " ranks.";
    }

    ASSERT_EQ(0, prepareSimulation());
    setOutputTag("analytic");
    ASSERT_EQ(0, runMdrun(1, std::nullopt));

    const std::string metatomicName =
            interaction_function[InteractionFunction::MetatomicPotentialEnergy].longname;
    const std::string ljName = interaction_function[InteractionFunction::LennardJonesShortRange].longname;
    const auto analyticTolerance =
            relativeToleranceAsFloatingPoint(c_analyticMagnitude, c_analyticRelative);

    TrajectoryFrameReader trajectory(runner_.fullPrecisionTrajectoryFileName_);
    auto energies  = openEnergyFileToReadTerms(runner_.edrFileName_, { metatomicName, ljName });
    int  numFrames = 0;
    int  numPairs  = 0;
    do
    {
        const auto trajectoryFrame = trajectory.frame();
        const auto energyFrame     = energies->frame();
        SCOPED_TRACE(trajectoryFrame.frameName());
        ASSERT_TRUE(trajectoryFrame.hasBox());

        matrix box;
        for (int dim = 0; dim < DIM; ++dim)
        {
            for (int dim2 = 0; dim2 < DIM; ++dim2)
            {
                box[dim][dim2] = trajectoryFrame.box()[dim][dim2];
            }
        }
        const auto expected = analyticLennardJones(trajectoryFrame.x(), box, GetParam().cutoff);
        numPairs += expected.numPairs;
        // a pair at the cutoff would make the comparison depend on rounding
        EXPECT_GT(expected.cutoffClearance, 1e-3);
        ASSERT_EQ(trajectoryFrame.f().size(), expected.forces.size());
        EXPECT_REAL_EQ_TOL(expected.energy, energyFrame.at(metatomicName), analyticTolerance);
        EXPECT_REAL_EQ_TOL(0.0, energyFrame.at(ljName), absoluteTolerance(1.0e-4));
        for (std::size_t atom = 0; atom < expected.forces.size(); ++atom)
        {
            for (int dim = 0; dim < DIM; ++dim)
            {
                EXPECT_REAL_EQ_TOL(expected.forces[atom][dim], trajectoryFrame.f()[atom][dim], analyticTolerance)
                        << "atom " << atom << " dimension " << dim;
            }
        }
        ++numFrames;
        const bool moreTrajectory = trajectory.readNextFrame();
        const bool moreEnergy     = energies->readNextFrame();
        if (!moreTrajectory || !moreEnergy)
        {
            EXPECT_EQ(moreTrajectory, moreEnergy)
                    << "Energy and trajectory files do not contain the same number of frames";
            break;
        }
    } while (true);
    EXPECT_EQ(5, numFrames);
    EXPECT_GT(numPairs, 0);
}

TEST_P(MetatomicForceProviderTest, MatchesOneRankRun)
{
    const int numRanks = getNumberOfTestMpiRanks();
    if (numRanks < 2)
    {
        GTEST_SKIP() << "This comparison needs at least two ranks.";
    }
#if !GMX_THREAD_MPI
    GTEST_SKIP()
            << "The one-rank reference is launched in this process, which requires thread-MPI.";
#endif

    ASSERT_EQ(0, prepareSimulation());
    setOutputTag("reference");
    ASSERT_EQ(0, runMdrun(1, std::nullopt));
    const std::string referenceEdr = runner_.edrFileName_;
    const std::string referenceTrr = runner_.fullPrecisionTrajectoryFileName_;

    // the domains are split along x, then y, then z
    const std::array<int, 3> ddGrid = { 2, numRanks >= 4 ? 2 : 1, numRanks / 4 >= 2 ? 2 : 1 };
    ASSERT_EQ(numRanks, ddGrid[XX] * ddGrid[YY] * ddGrid[ZZ]);
    setOutputTag("parallel");
    ASSERT_EQ(0, runMdrun(numRanks, ddGrid));

    const std::string metatomicName =
            interaction_function[InteractionFunction::MetatomicPotentialEnergy].longname;
    EnergyTermsToCompare energiesToCompare{ {
            { metatomicName, relativeToleranceAsFloatingPoint(c_energyMagnitude, c_energyRelative) },
    } };
    compareEnergies(
            referenceEdr, runner_.edrFileName_, energiesToCompare, MaxNumFrames::compareAllFrames());

    TrajectoryFrameMatchSettings match;
    match.coordinatesComparison     = ComparisonConditions::NoComparison;
    match.velocitiesComparison      = ComparisonConditions::NoComparison;
    match.forcesComparison          = ComparisonConditions::MustCompare;
    match.handlePbcIfPossible       = false;
    TrajectoryTolerances tolerances = TrajectoryComparison::s_defaultTrajectoryTolerances;
    tolerances.forces = relativeToleranceAsFloatingPoint(c_forceMagnitude, c_forceRelative);
    compareTrajectories(referenceTrr,
                        runner_.fullPrecisionTrajectoryFileName_,
                        TrajectoryComparison(match, tolerances));
}

// 12 argon atoms far apart in a 6.05 nm cubic box, and 64 atoms in a skewed box, where
// the lattice shift of a pair differs from its cell shift times the box diagonal.
INSTANTIATE_TEST_SUITE_P(
        Argon,
        MetatomicForceProviderTest,
        ::testing::Values(ArgonCase{ "CubicBox", 0.9, 1.2, std::nullopt },
                          ArgonCase{ "SkewedBox",
                                     0.45,
                                     0.49,
                                     std::array<std::array<double, 3>, 3>{
                                             { { 2, 0, 0 }, { 0.95, 1.9, 0 }, { 0.95, 0.9, 1.9 } } } }),
        [](const ::testing::TestParamInfo<ArgonCase>& info) { return info.param.name; });

} // namespace
} // namespace test
} // namespace gmx
