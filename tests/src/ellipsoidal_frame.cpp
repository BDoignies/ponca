/*
 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

/*!
 * \file tests/src/ellipsoidal_frame.cpp
 * \brief Test validity of EllipsoidalNeighborhoodFrame
 */

#include "../common/testing.h"
#include "../common/testUtils.h"

#include <Ponca/Fitting>

#include <utility>
#include <vector>
#include <cmath>

using namespace std;

template <typename DataPoint>
void testFrame()
{
    using Scalar     = typename DataPoint::Scalar;
    using VectorType = typename DataPoint::VectorType;
    using MatrixType = typename DataPoint::MatrixType;
    using Frame      = Ponca::EllipsoidalNeighborhoodFrame<DataPoint>;
    static_assert(Ponca::IsNeighborhoodFrame<Frame>);

    const Scalar epsilon     = testEpsilon<Scalar>();
    const Scalar centerScale = Eigen::internal::random<Scalar>(1, 5);
    const VectorType center  = centerScale * VectorType::Random();

    // Random orthonormal basis (extract Q from QR factorization of random matrix)
    const MatrixType rotation = MatrixType(MatrixType::Random().householderQr().householderQ());
    
    // Scale column for "distorded" ellipses
    VectorType axes[DataPoint::Dim];
    for (int i = 0; i < DataPoint::Dim; ++i)
        axes[i] = rotation.col(i) * Eigen::internal::random<Scalar>(Scalar(0.5), Scalar(5));

    // Verify the change of basis matrix (i.e. projection of axes to unit vectors)
    const Frame frame(center, axes);
    for (int i = 0; i < DataPoint::Dim; ++i)
    {
        VERIFY((frame.convertToLocalBasis(center + axes[i]) - VectorType::Unit(i)).norm() < epsilon);
    }

    // Verify that covertToGlobal(convertToLocal) = identity
    const VectorType q = VectorType::Random() * Eigen::internal::random<Scalar>(0, 10);
    VERIFY((frame.convertToGlobalBasis(frame.convertToLocalBasis(q)) - q).norm() < epsilon);
    VERIFY((frame.convertToGlobalBasis(frame.convertToLocalBasis(q, false), false) - q).norm() < epsilon);

    // Verify identity matrix corresponds to centered frame
    const Frame identityFrame(center); // Default axes is identity
    const Ponca::CenteredNeighborhoodFrame<DataPoint> centeredFrame(center);
    VERIFY((identityFrame.convertToLocalBasis(q) - centeredFrame.convertToLocalBasis(q)).norm() < epsilon);
}

template <typename DataPoint>
void testPolarFrame()
{
    using Scalar     = typename DataPoint::Scalar;
    using VectorType = typename DataPoint::VectorType;
    using MatrixType = typename DataPoint::MatrixType;
    using Frame      = Ponca::PolarEllipsoidalNeighborhoodFrame<DataPoint>;
    using CartFrame  = Ponca::EllipsoidalNeighborhoodFrame<DataPoint>;
    using AnglesType = typename Frame::AnglesType;
    static_assert(Ponca::IsNeighborhoodFrame<Frame>);

    const Scalar epsilon     = testEpsilon<Scalar>();
    const Scalar centerScale = Eigen::internal::random<Scalar>(1, 5);
    const VectorType center  = centerScale * VectorType::Random();
    const VectorType q       = VectorType::Random() * Eigen::internal::random<Scalar>(0, 10);

    // Default axes are identity
    {
        const Frame frame(center);
        VERIFY((frame.axes() - MatrixType::Identity()).norm() < epsilon);
        VERIFY((frame.scales() - VectorType::Ones()).norm() < epsilon);
    }

    // Cartesian => Polar 
    {

        const MatrixType rotation = MatrixType(MatrixType::Random().householderQr().householderQ());
        MatrixType axes;
        for (int i = 0; i < DataPoint::Dim; ++i)
            axes.col(i) = rotation.col(i) * Eigen::internal::random<Scalar>(Scalar(0.5), Scalar(5));

        // "Polar" and Cartesian are the same when built the same way
        const Frame frame(center, axes);
        const CartFrame cartFrame(center, axes);
        for (int i = 0; i < DataPoint::Dim; ++i)
            VERIFY(std::abs(frame.scales()(i) - axes.col(i).norm()) < epsilon);

        // Polar is the same as Cartesian
        const Frame polarFrame(center, frame.scales(), frame.angles());
        VERIFY((polarFrame.axes() - axes).norm() < epsilon);
        VERIFY((polarFrame.inverseAxes() - cartFrame.inverseAxes()).norm() < epsilon);

        // Same frames should map to same points
        VERIFY((polarFrame.convertToLocalBasis(q) - cartFrame.convertToLocalBasis(q)).norm() < epsilon);
        VERIFY((polarFrame.convertToGlobalBasis(polarFrame.convertToLocalBasis(q)) - q).norm() < epsilon);
    }

    // Polar => Cartesian
    {
        // Random polar data
        VectorType scales = VectorType::Random().cwiseAbs() + VectorType::Constant(Scalar(0.5));
        AnglesType angles = AnglesType::Random() * Scalar(M_PI);

        Frame f(center, scales, angles);

        // Scale is correct
        for (int i = 0; i < DataPoint::Dim; ++i)
            VERIFY(std::abs(f.axis(i).norm() - scales(i)) < epsilon);
        
        // Polar frame built with cartesian axes gives same scales / axes
        Frame g(center, f.axes());
        VERIFY((g.axes() - f.axes()).norm() < epsilon);
        VERIFY((g.scales() - scales).norm() < epsilon);

        // Check both are synchron
        f.setScales(Scalar(2) * scales);
        VERIFY((f.axes() - Scalar(2) * g.axes()).norm() < epsilon);
        VERIFY((f.inverseAxes() * f.axes() - MatrixType::Identity()).norm() < epsilon);

        f.setAngles(g.angles());
        VERIFY((f.axes() - Scalar(2) * g.axes()).norm() < epsilon);
    }
}

template <typename DataPoint, typename WeightKernel>
void testDistWeightFilter()
{
    using Scalar         = typename DataPoint::Scalar;
    using VectorType     = typename DataPoint::VectorType;
    using MatrixType     = typename DataPoint::MatrixType;
    using Filter         = Ponca::DistWeightEllipsoidalFilter<DataPoint, WeightKernel>;
    using CenteredFilter = Ponca::DistWeightFilter<DataPoint, WeightKernel>;
    static_assert(Ponca::IsNeighborhoodFilter<Filter>);
    static_assert(Ponca::IsNeighborhoodFrame<Filter>);

    const Scalar epsilon     = testEpsilon<Scalar>();
    const Scalar centerScale = Eigen::internal::random<Scalar>(1, 5);
    const VectorType center  = centerScale * VectorType::Random();
    const Scalar t           = Eigen::internal::random<Scalar>(Scalar(0.5), Scalar(3));


    // Verify identity matrix corresponds to centered frame
    {
        const Filter identityFilter(center, t);
        const CenteredFilter centeredFilter(center, t);

        const VectorType q = identityFilter.convertToGlobalBasis(VectorType::Random().normalized() * t);
        const DataPoint dq(q);

        // operator()
        VERIFY(std::abs(identityFilter(dq).first - centeredFilter(dq).first) < epsilon);
        VERIFY((identityFilter(dq).second - centeredFilter(dq).second).norm() < epsilon);

        // Space derivatives
        VERIFY((identityFilter.spacedw(q, dq) - centeredFilter.spacedw(q, dq)).norm() < epsilon);
        VERIFY((identityFilter.spaced2w(q, dq) - centeredFilter.spaced2w(q, dq)).norm() < epsilon);
        // Scale derivatives
        VERIFY(std::abs(identityFilter.scaledw(q, dq) - centeredFilter.scaledw(q, dq)) < epsilon);
        VERIFY(std::abs(identityFilter.scaled2w(q, dq) - centeredFilter.scaled2w(q, dq)) < epsilon);
        // Cross derivatives
        VERIFY((identityFilter.scaleSpaced2w(q, dq) - centeredFilter.scaleSpaced2w(q, dq)).norm() < epsilon);
    }
}

template <typename DataPoint, typename WeightKernel>
void testPolarDistWeightFilter()
{
    using Scalar     = typename DataPoint::Scalar;
    using MatrixType = typename DataPoint::MatrixType;
    using VectorType = typename DataPoint::VectorType;
    using Filter     = Ponca::PolarDistWeightFilter<DataPoint, WeightKernel>;
    using CartFilter = Ponca::DistWeightEllipsoidalFilter<DataPoint, WeightKernel>;
    using AnglesType = typename Filter::AnglesType;

    const Scalar epsilon     = testEpsilon<Scalar>();
    const Scalar centerScale = Eigen::internal::random<Scalar>(1, 5);
    const VectorType center  = centerScale * VectorType::Random();
    const Scalar t           = Eigen::internal::random<Scalar>(Scalar(1), Scalar(3));

    const MatrixType rotation = MatrixType(MatrixType::Random().householderQr().householderQ());
    const VectorType axesLen  = VectorType::Random().cwiseAbs() + VectorType::Constant(Scalar(0.5));
    const Filter cartBuilt(center, t, MatrixType(rotation * axesLen.asDiagonal()));
    const VectorType scales = cartBuilt.scales();
    const AnglesType angles = cartBuilt.angles();
    const Filter filter(center, t, scales, angles);

    static_assert(Ponca::IsNeighborhoodFilter<Filter>);
    static_assert(Ponca::IsNeighborhoodFrame<Filter>);

    const VectorType lq =
        VectorType::Random().normalized() * Eigen::internal::random<Scalar>(Scalar(0.2), Scalar(0.8)) * t;
    const VectorType q = filter.convertToGlobalBasis(lq);
    const DataPoint dq(q);

    // Space / scale derivatives are the same as the cartesian filter
    {
        const CartFilter cartFilter(center, t, filter.axes());
        VERIFY(std::abs(filter(dq).first - cartFilter(dq).first) < epsilon);
        VERIFY((filter.spacedw(q, dq) - cartFilter.spacedw(q, dq)).norm() < epsilon);
        VERIFY((filter.spaced2w(q, dq) - cartFilter.spaced2w(q, dq)).norm() < epsilon);
        VERIFY(std::abs(filter.scaledw(q, dq) - cartFilter.scaledw(q, dq)) < epsilon);
        VERIFY(std::abs(filter.scaled2w(q, dq) - cartFilter.scaled2w(q, dq)) < epsilon);
        VERIFY((filter.scaleSpaced2w(q, dq) - cartFilter.scaleSpaced2w(q, dq)).norm() < epsilon);
        VERIFY(std::abs(filter.distance(q) - lq.norm()) < epsilon);
    }

    // There is a parametrization problem in 0, verify derivatives are correct here 
    VERIFY(filter.axesScalesdDist(center, DataPoint(center)).norm() == Scalar(0));
    VERIFY(filter.axesAnglesdDist(center, DataPoint(center)).norm() == Scalar(0));
}

template <typename Scalar, int Dim>
void callSubTests()
{
    using Point = Ponca::PointPositionNormal<Scalar, Dim>;

    for (int i = 0; i < g_repeat; ++i)
    {
        CALL_SUBTEST((testFrame<Point>()));
        CALL_SUBTEST((testPolarFrame<Point>()));
        CALL_SUBTEST((testDistWeightFilter<Point, Ponca::SmoothWeightKernel<Scalar>>()));
        CALL_SUBTEST((testDistWeightFilter<Point, Ponca::GaussianWeightKernel<Scalar>>()));
        CALL_SUBTEST((testPolarDistWeightFilter<Point, Ponca::SmoothWeightKernel<Scalar>>()));
        CALL_SUBTEST((testPolarDistWeightFilter<Point, Ponca::GaussianWeightKernel<Scalar>>()));
    }
}

int main(const int argc, char** argv)
{
    if (!init_testing(argc, argv))
        return EXIT_FAILURE;

    cout << "Test EllipsoidalNeighborhoodFrame : " << flush;

    cout << "float" << flush;
    callSubTests<float, 3>();
    cout << " (ok), " << flush;
    cout << "double" << flush;
    callSubTests<double, 3>();
    callSubTests<double, 2>();
    callSubTests<double, 4>();
    cout << " (ok), " << flush;
    cout << "long double" << flush;
    callSubTests<long double, 3>();
    cout << " (ok)" << endl;
}
