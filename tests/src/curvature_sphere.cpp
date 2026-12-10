/*
 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

/*!
 * \file tests/src/curvature_sphere.cpp
 * \brief Test that the curvature estimators recover the curvature of a sphere
 */

#include "../common/testing.h"
#include "../common/testUtils.h"
#include "../split_test_helper.h"

#include <Ponca/Fitting>
#include <Ponca/SpatialPartitioning>

#include <algorithm>
#include <vector>

using namespace std;
using namespace Ponca;

/// Returns the normal used by the estimator at the evaluation point, or the input normal when not available
template <typename Fit, typename DataPoint>
typename DataPoint::VectorType estimatorNormal(const Fit& fit, const DataPoint& evalPoint)
{
    if constexpr (ProvidesTangentPlaneBasis<Fit>)
        return fit.tangentPlaneBasis().tangentPlaneBasisMat().row(0).transpose();
    else if constexpr (ProvidesImplicitPrimitive<Fit>)
        return fit.implicitPrimitive().primitiveGradient(evalPoint.pos()).normalized();
    else
        return evalPoint.normal();
}

/*!
 * \brief Sample a sphere and check the curvatures estimated by Fit at random points
 *
 * \param _bAddNoise Add noise on both positions and normals
 * \param _bUnoriented Randomly flip input normals (for estimators that do not rely on normal orientation)
 */
template <typename DataPoint, typename Fit>
void testFunction(bool _bAddNoise = false, bool _bUnoriented = false)
{
    using Scalar     = typename DataPoint::Scalar;
    using VectorType = typename DataPoint::VectorType;

    const int nbPoints      = Eigen::internal::random<int>(10000, 20000);
    const Scalar radius     = Eigen::internal::random<Scalar>(1, 10);
    const VectorType center = VectorType::Random() * Eigen::internal::random<Scalar>(1, 100);
    const Scalar scale      = Scalar(0.3) * radius;

    vector<DataPoint> points(nbPoints);
    for (auto& p : points)
        p = getPointOnSphere<DataPoint>(radius, center, _bAddNoise, _bAddNoise, _bUnoriented);

    KdTreeDense<DataPoint> tree(points);

    // Loose bounds, shared by all methods
    const Scalar curvatureEpsilon = Scalar(0.5);  // relative error on curvature values: |k - s/r| * r
    const Scalar directionEpsilon = Scalar(0.1);  // principal directions vs. sphere normal and each other: |d . n|
    const Scalar frameEpsilon     = Scalar(1e-3); // principal directions: unit, in the estimator tangent plane

    const int nbTests = QUICK_TESTS ? 1 : 20;
    for (int test = 0; test < nbTests; ++test)
    {
        const int i                = Eigen::internal::random<int>(0, nbPoints - 1);
        const DataPoint& evalPoint = points[i];

        // Neighbors sorted by distance (required by the hexagram triangle generation of CNC)
        vector<int> neighbors{i};
        for (int j : tree.rangeNeighbors(i, scale))
            neighbors.push_back(j);
        std::sort(neighbors.begin() + 1, neighbors.end(), [&](int a, int b) {
            return (points[a].pos() - evalPoint.pos()).squaredNorm() <
                   (points[b].pos() - evalPoint.pos()).squaredNorm();
        });

        Fit fit;
        (void)fit.setNeighborFilter({evalPoint, scale});
        VERIFY(fit.computeWithIds(neighbors, points) == STABLE);

        // Expected curvature, signed according to the orientation of the estimator's normal
        const VectorType trueNormal = (evalPoint.pos() - center).normalized();
        const VectorType normal     = estimatorNormal(fit, evalPoint);
        const Scalar k              = (normal.dot(trueNormal) > Scalar(0) ? Scalar(1) : Scalar(-1)) / radius;

        VERIFY(std::abs(fit.kMean() - k) * radius < curvatureEpsilon);

        if constexpr (ProvidesPrincipalCurvatures<Fit>)
        {
            const auto& tensor = fit.curvatureTensor();

            VERIFY(tensor.kmin() <= tensor.kmax());
            VERIFY(std::abs(tensor.kmin() - k) * radius < curvatureEpsilon);
            VERIFY(std::abs(tensor.kmax() - k) * radius < curvatureEpsilon);

            // sqrt(K) is the geometric mean of |kmin| and |kmax|: same bound as the curvature values
            VERIFY(tensor.GaussianCurvature() > Scalar(0));
            VERIFY(std::abs(std::sqrt(tensor.GaussianCurvature()) * radius - Scalar(1)) < curvatureEpsilon);

            const VectorType dmin = tensor.kminDirection();
            const VectorType dmax = tensor.kmaxDirection();
            VERIFY(std::abs(dmin.norm() - Scalar(1)) < frameEpsilon);
            VERIFY(std::abs(dmax.norm() - Scalar(1)) < frameEpsilon);
            VERIFY(std::abs(dmin.dot(normal)) < frameEpsilon);
            VERIFY(std::abs(dmax.dot(normal)) < frameEpsilon);

            // At umbilic points, the eigenvectors of a non-symmetric Weingarten map (eg. -I^{-1}II of a height field)
            // can be far from orthogonal: only a loose bound is used
            VERIFY(std::abs(dmin.dot(dmax)) < directionEpsilon);
            VERIFY(std::abs(dmin.dot(trueNormal)) < directionEpsilon);
            VERIFY(std::abs(dmax.dot(trueNormal)) < directionEpsilon);
        }
    }
}

template <typename Scalar, int Dim>
void callSubTests()
{
    using Point = PointPositionNormal<Scalar, Dim>;

    using WeightSmoothFunc   = DistWeightFilter<Point, SmoothWeightKernel<Scalar>>;
    using WeightConstantFunc = DistWeightFilter<Point, ConstantWeightKernel<Scalar>>;

    // Algebraic sphere fits: mean curvature only
    using FitOrientedSphere   = Basket<Point, WeightSmoothFunc, OrientedSphereFit>;
    using FitUnorientedSphere = Basket<Point, WeightSmoothFunc, UnorientedSphereFit>;
    using FitSphere           = Basket<Point, WeightSmoothFunc, SphereFit>;

    // Weingarten map from the spatial derivatives of the normal field
    using FitAPSS = BasketDiff<FitOrientedSphere, FitSpaceDer, OrientedSphereDer, NormalDerivativeWeingartenEstimator,
                               WeingartenCurvatureEstimatorDer>;
    using FitASO  = BasketDiff<FitOrientedSphere, FitSpaceDer, OrientedSphereDer, MlsSphereFitDer,
                               NormalDerivativeWeingartenEstimator, WeingartenCurvatureEstimatorDer>;
    using FitCovariancePlaneDer =
        BasketDiff<Basket<Point, WeightSmoothFunc, CovariancePlaneFit>, FitSpaceDer, CovariancePlaneDer,
                   NormalDerivativeWeingartenEstimator, WeingartenCurvatureEstimatorDer>;

    // Weingarten map from the fundamental forms of a height field
    using FitMongeSmooth             = Basket<Point, WeightSmoothFunc, MongePatchQuadraticFit>;
    using FitMongeConstant           = Basket<Point, WeightConstantFunc, MongePatchQuadraticFit>;
    using FitMongeRestrictedSmooth   = Basket<Point, WeightSmoothFunc, MongePatchRestrictedQuadraticFit>;
    using FitMongeRestrictedConstant = Basket<Point, WeightConstantFunc, MongePatchRestrictedQuadraticFit>;
    using FitWaveJetSmooth           = Basket<Point, WeightSmoothFunc, WaveJet>;
    using FitWaveJetConstant         = Basket<Point, WeightConstantFunc, WaveJet>;
    using FitOrientedWaveJet         = Basket<Point, WeightSmoothFunc, OrientedWaveJet>;

    // CNC
    using FitCNCIndependent = CNC<Point, IndependentGeneration>;
    using FitCNCUniform     = CNC<Point, UniformGeneration>;
    using FitCNCHexagram    = CNC<Point, HexagramGeneration>;
    using FitCNCAvgHexagram = CNC<Point, AvgHexagramGeneration>;

    for (const bool noise : {false, true})
    {
        cout << (noise ? "Testing with noisy sphere..." : "Testing with perfect sphere...") << endl;
        for (int i = 0; i < g_repeat; ++i)
        {
            CALL_SUBTEST((testFunction<Point, FitOrientedSphere>(noise)));
            CALL_SUBTEST((testFunction<Point, FitUnorientedSphere>(noise, true)));
            CALL_SUBTEST((testFunction<Point, FitSphere>(noise, true)));
            CALL_SUBTEST((testFunction<Point, FitAPSS>(noise)));
            CALL_SUBTEST((testFunction<Point, FitASO>(noise)));
            CALL_SUBTEST((testFunction<Point, FitCovariancePlaneDer>(noise)));
            CALL_SUBTEST((testFunction<Point, FitMongeSmooth>(noise)));
            CALL_SUBTEST((testFunction<Point, FitMongeConstant>(noise)));
            CALL_SUBTEST((testFunction<Point, FitMongeRestrictedSmooth>(noise)));
            CALL_SUBTEST((testFunction<Point, FitMongeRestrictedConstant>(noise)));
            CALL_SUBTEST((testFunction<Point, FitWaveJetSmooth>(noise)));
            CALL_SUBTEST((testFunction<Point, FitWaveJetConstant>(noise)));
            CALL_SUBTEST((testFunction<Point, FitOrientedWaveJet>(noise)));
            CALL_SUBTEST((testFunction<Point, FitCNCIndependent>(noise)));
            CALL_SUBTEST((testFunction<Point, FitCNCUniform>(noise)));
            CALL_SUBTEST((testFunction<Point, FitCNCHexagram>(noise)));
            CALL_SUBTEST((testFunction<Point, FitCNCAvgHexagram>(noise)));
        }
        cout << "Ok!" << endl;
    }
}

int main(int argc, char** argv)
{
    if (!init_testing(argc, argv))
    {
        return EXIT_FAILURE;
    }

    cout << "Test curvature estimation on spheres with float" << endl;
    CALL_SUBTEST_1((callSubTests<float, 3>()));
    cout << "Test curvature estimation on spheres with double" << endl;
    CALL_SUBTEST_2((callSubTests<double, 3>()));
    cout << "Test curvature estimation on spheres with long double" << endl;
    CALL_SUBTEST_3((callSubTests<long double, 3>()));
}
