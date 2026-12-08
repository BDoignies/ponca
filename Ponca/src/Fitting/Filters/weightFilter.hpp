/*
 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

#pragma once

template <class DataPoint, class WeightKernel>
typename DistWeightFilter<DataPoint, WeightKernel>::WeightReturnType DistWeightFilter<
    DataPoint, WeightKernel>::operator()(const DataPoint& _q) const
{
    const auto lq = NeighborhoodFrame::convertToLocalBasis(_q.pos());
    Scalar d      = lq.norm();
    if (isCompact) // compile-time branching
        return {(d <= m_t) ? m_wk.f(d / m_t) : Scalar(0.), lq};
    else
        return {m_wk.f(d / m_t), lq};
}

template <class DataPoint, class WeightKernel>
typename DistWeightFilter<DataPoint, WeightKernel>::VectorType DistWeightFilter<DataPoint, WeightKernel>::spacedw(
    const VectorType& _q, const DataPoint&) const
    requires Ponca::KernelProvidesFirstOrderDerivative<WeightKernel>
{
    VectorType result = VectorType::Zero();
    const auto q      = NeighborhoodFrame::convertToLocalBasis(_q);
    Scalar d          = q.norm();
    // isCompact is tested at compile-time
    if ((!isCompact) || (d <= m_t && d != Scalar(0.)))
        result = (q / (d * m_t)) * m_wk.df(d / m_t);
    return result;
}

template <class DataPoint, class WeightKernel>
typename DistWeightFilter<DataPoint, WeightKernel>::MatrixType DistWeightFilter<DataPoint, WeightKernel>::spaced2w(
    const VectorType& _q, const DataPoint&) const
    requires Ponca::KernelProvidesSecondOrderDerivative<WeightKernel>
{
    MatrixType result = MatrixType::Zero();
    const auto q      = NeighborhoodFrame::convertToLocalBasis(_q);
    Scalar d          = q.norm();
    if ((!isCompact) || (d <= m_t && d != Scalar(0.)))
    {
        Scalar der = m_wk.df(d / m_t);
        result     = q * q.transpose() / d * (m_wk.ddf(d / m_t) / m_t - der / d);
        result.diagonal().array() += der;
        result *= Scalar(1.) / (m_t * d);
    }
    return result;
}

template <class DataPoint, class WeightKernel>
typename DistWeightFilter<DataPoint, WeightKernel>::Scalar DistWeightFilter<DataPoint, WeightKernel>::scaledw(
    const VectorType& _q, const DataPoint&) const
    requires Ponca::KernelProvidesFirstOrderDerivative<WeightKernel>
{
    Scalar d = NeighborhoodFrame::convertToLocalBasis(_q).norm();
    return ((!isCompact) || (d <= m_t)) ? Scalar(-d * m_wk.df(d / m_t) / (m_t * m_t)) : Scalar(0.);
}

template <class DataPoint, class WeightKernel>
typename DistWeightFilter<DataPoint, WeightKernel>::Scalar DistWeightFilter<DataPoint, WeightKernel>::scaled2w(
    const VectorType& _q, const DataPoint&) const
    requires Ponca::KernelProvidesSecondOrderDerivative<WeightKernel>
{
    Scalar d = NeighborhoodFrame::convertToLocalBasis(_q).norm();
    return ((!isCompact) || (d <= m_t)) ? Scalar(Scalar(2.) * d / (m_t * m_t * m_t) * m_wk.df(d / m_t) +
                                                 d * d / (m_t * m_t * m_t * m_t) * m_wk.ddf(d / m_t))
                                        : Scalar(0.);
}

template <class DataPoint, class WeightKernel>
typename DistWeightFilter<DataPoint, WeightKernel>::VectorType DistWeightFilter<DataPoint, WeightKernel>::scaleSpaced2w(
    const VectorType& _q, const DataPoint&) const
    requires Ponca::KernelProvidesSecondOrderDerivative<WeightKernel>
{
    VectorType result = VectorType::Zero();
    const auto q      = NeighborhoodFrame::convertToLocalBasis(_q);
    Scalar d          = q.norm();
    if ((!isCompact) || (d <= m_t && d != Scalar(0.)))
        result = -q / (m_t * m_t) * (m_wk.df(d / m_t) / d + m_wk.ddf(d / m_t) / m_t);
    return result;
}


template <class DataPoint, class WeightKernel, class Frame>
typename DistWeightEllipsoidalFilter<DataPoint, WeightKernel, Frame>::WeightReturnType DistWeightEllipsoidalFilter<
    DataPoint, WeightKernel, Frame>::operator()(const DataPoint& _q) const
{
    const auto lq = NeighborhoodFrame::convertToLocalBasis(_q.pos());
    Scalar d      = lq.norm();
    if (isCompact) // compile-time branching
        return {(d <= m_t) ? m_wk.f(d / m_t) : Scalar(0.), lq};
    else
        return {m_wk.f(d / m_t), lq};
}

template <class DataPoint, class WeightKernel, class Frame>
typename DistWeightEllipsoidalFilter<DataPoint, WeightKernel, Frame>::VectorType
DistWeightEllipsoidalFilter<DataPoint, WeightKernel, Frame>::spacedw(const VectorType& _q, const DataPoint&) const
    requires Ponca::KernelProvidesFirstOrderDerivative<WeightKernel>
{
    VectorType result = VectorType::Zero();
    const auto q      = NeighborhoodFrame::convertToLocalBasis(_q);
    Scalar d          = q.norm();
    // isCompact is tested at compile-time
    // Same derivative DistWeightFilter but scaled by A^(-T)
    if ((!isCompact) || (d <= m_t && d != Scalar(0.)))
        result = NeighborhoodFrame::inverseAxes().transpose() * ((q / (d * m_t)) * m_wk.df(d / m_t));
    return result;
}

template <class DataPoint, class WeightKernel, class Frame>
typename DistWeightEllipsoidalFilter<DataPoint, WeightKernel, Frame>::MatrixType
DistWeightEllipsoidalFilter<DataPoint, WeightKernel, Frame>::spaced2w(const VectorType& _q, const DataPoint&) const
    requires Ponca::KernelProvidesSecondOrderDerivative<WeightKernel>
{
    MatrixType result = MatrixType::Zero();
    const auto q      = NeighborhoodFrame::convertToLocalBasis(_q);
    Scalar d          = q.norm();
    if ((!isCompact) || (d <= m_t && d != Scalar(0.)))
    {
        // Same derivative as DistWeightFilter here
        Scalar der = m_wk.df(d / m_t);
        result     = q * q.transpose() / d * (m_wk.ddf(d / m_t) / m_t - der / d);
        result.diagonal().array() += der;
        result *= Scalar(1.) / (m_t * d);

        // Hessian = A^(-T) * H_f(A^-1(q - p)) * A^-1, with H_f = result
        const MatrixType& invAxes = NeighborhoodFrame::inverseAxes();
        result                    = invAxes.transpose() * result * invAxes;
    }
    return result;
}

template <class DataPoint, class WeightKernel, class Frame>
typename DistWeightEllipsoidalFilter<DataPoint, WeightKernel, Frame>::Scalar DistWeightEllipsoidalFilter<
    DataPoint, WeightKernel, Frame>::scaledw(const VectorType& _q, const DataPoint&) const
    requires Ponca::KernelProvidesFirstOrderDerivative<WeightKernel>
{
    // Same thing as DistWeightFilter
    Scalar d = NeighborhoodFrame::convertToLocalBasis(_q).norm();
    return ((!isCompact) || (d <= m_t)) ? Scalar(-d * m_wk.df(d / m_t) / (m_t * m_t)) : Scalar(0.);
}

template <class DataPoint, class WeightKernel, class Frame>
typename DistWeightEllipsoidalFilter<DataPoint, WeightKernel, Frame>::Scalar DistWeightEllipsoidalFilter<
    DataPoint, WeightKernel, Frame>::scaled2w(const VectorType& _q, const DataPoint&) const
    requires Ponca::KernelProvidesSecondOrderDerivative<WeightKernel>
{
    // Same thing as DistWeightFilter
    Scalar d = NeighborhoodFrame::convertToLocalBasis(_q).norm();
    return ((!isCompact) || (d <= m_t)) ? Scalar(Scalar(2.) * d / (m_t * m_t * m_t) * m_wk.df(d / m_t) +
                                                 d * d / (m_t * m_t * m_t * m_t) * m_wk.ddf(d / m_t))
                                        : Scalar(0.);
}

template <class DataPoint, class WeightKernel, class Frame>
typename DistWeightEllipsoidalFilter<DataPoint, WeightKernel, Frame>::VectorType
DistWeightEllipsoidalFilter<DataPoint, WeightKernel, Frame>::scaleSpaced2w(const VectorType& _q, const DataPoint&) const
    requires Ponca::KernelProvidesSecondOrderDerivative<WeightKernel>
{
    // Same derivative DistWeightFilter but scaled by A^(-T)
    VectorType result = VectorType::Zero();
    const auto q      = NeighborhoodFrame::convertToLocalBasis(_q);
    Scalar d          = q.norm();
    if ((!isCompact) || (d <= m_t && d != Scalar(0.)))
        result = NeighborhoodFrame::inverseAxes().transpose() *
                 (-q / (m_t * m_t) * (m_wk.df(d / m_t) / d + m_wk.ddf(d / m_t) / m_t));
    return result;
}

template <class DataPoint, class WeightKernel>
typename PolarDistWeightFilter<DataPoint, WeightKernel>::VectorType
PolarDistWeightFilter<DataPoint, WeightKernel>::axesScalesdDist(const VectorType& _q, const DataPoint&) const
{
    VectorType result = VectorType::Zero();
    const auto q      = NeighborhoodFrame::convertToLocalBasis(_q);
    Scalar d          = q.norm();
    if (d != Scalar(0.))
        result = -q.cwiseProduct(q).cwiseQuotient(NeighborhoodFrame::scales()) / d;
    return result;
}

template <class DataPoint, class WeightKernel>
typename PolarDistWeightFilter<DataPoint, WeightKernel>::AnglesType
PolarDistWeightFilter<DataPoint, WeightKernel>::axesAnglesdDist(const VectorType& _q, const DataPoint&) const
{
    AnglesType result = AnglesType::Zero();
    const auto q      = NeighborhoodFrame::convertToLocalBasis(_q);
    Scalar d          = q.norm();
    if (d != Scalar(0.))
    {
        // Gradient of d w.r.t. the global position
        const VectorType g = NeighborhoodFrame::inverseAxes().transpose() * q / d;
        for (int i = 0; i < DataPoint::Dim; ++i)
            for (int k = 0; k < DataPoint::Dim - 1; ++k)
                result(k, i) = -q(i) * g.dot(NeighborhoodFrame::hypersphericalAngleDerivative(
                                           NeighborhoodFrame::scales()(i), NeighborhoodFrame::angles().col(i), k));
    }
    return result;
}

template <class DataPoint, class WeightKernel>
typename PolarDistWeightFilter<DataPoint, WeightKernel>::VectorType
PolarDistWeightFilter<DataPoint, WeightKernel>::axesScalesdw(const VectorType& _q, const DataPoint& _attr) const
    requires Ponca::KernelProvidesFirstOrderDerivative<WeightKernel>
{
    return distToWeightFactor(distance(_q)) * axesScalesdDist(_q, _attr);
}

template <class DataPoint, class WeightKernel>
typename PolarDistWeightFilter<DataPoint, WeightKernel>::AnglesType
PolarDistWeightFilter<DataPoint, WeightKernel>::axesAnglesdw(const VectorType& _q, const DataPoint& _attr) const
    requires Ponca::KernelProvidesFirstOrderDerivative<WeightKernel>
{
    return distToWeightFactor(distance(_q)) * axesAnglesdDist(_q, _attr);
}
