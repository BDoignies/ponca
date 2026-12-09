/*
 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/
#include <algorithm>
#include <optional>
#include <span>
#include <string>
#include <variant>

#include <nanobind/stl/optional.h>
#include <nanobind/stl/variant.h>

#include "FittingList.h"
#include "../SpatialPartitioning/pykdtree.h"

// This file is the main binding code for the Fitting module.
//
// The philosophy is to avoid lambdas as much as possible and rely
// on plain functors instead. Lambdas may or may not be supported by
// some device code. In CUDA for instance, only one layer of lambda
// is supported. Function pointers can not be used either, as host
// pointers can not be called from device code.
//
// Functors only see the views of the point clouds (see view()), which
// are the same on every device.

/**
 * \brief Adds a computation to the PyComputeObject
 *
 * The main purpose of this function is to fill the outputDimension
 * which the PyCo can not do (it only sees the id);
 *
 * This function may throw if the computation is not supported by the object.
 *
 * \param self The instance of the object
 * \param id The computation to be performed
 * \param data The input array.
 */
template <typename PyCo>
void addComputation(PyCo& self, Computation id, nb::ndarray<typename PyCo::Scalar> data)
{
    ComputationDescriptor<typename PyCo::Scalar> descriptor;
    descriptor.id         = static_cast<size_t>(id);
    descriptor.outputDims = ComputeOutputDimension<PyCo>(id, nb::ndarray<>(data));
    descriptor.inputData  = data;

    self.addComputation(std::move(descriptor));
}

/**
 * \brief Sets the neighborhoods of a compute object, rejecting invalid configurations
 *
 * The neighbors of a center are its k nearest neighbors when k is given (which requires a KDTree), and the points
 * within the radius otherwise. Filters that weight neighbors with a scale (see Ponca::ProvidesScale) require the
 * radius, even with k, while other filters would ignore it with k, so it must not be given then.
 *
 * Bounds of k are not checked here, as they depend on the kdtree (see PerformKDTreeComputation).
 *
 * \param self The instance of the object
 * \param centers Filter centers
 * \param radius Radius of each filter, or of every filter
 * \param k Number of neighbors of each filter, or of every filter
 * \param normals Normal of each filter
 */
template <typename PyCo>
void setNeighborFilter(
    PyCo& self, const PyVectorArray<typename PyCo::Point>& centers,
    const std::optional<std::variant<PyScalarArray<typename PyCo::Point>, typename PyCo::Scalar>>& radius,
    const std::optional<std::variant<typename PyCo::PyIndexArray, int>>& k,
    const PyVectorArray<typename PyCo::Point>& normals)
{
    using Scalar      = typename PyCo::Scalar;
    using RadiusArray = PyScalarArray<typename PyCo::Point>;
    using IndexArray  = typename PyCo::PyIndexArray;

    if (!radius && !k)
        throw std::invalid_argument("Either a radius or a number of neighbors (k) must be given");

    if constexpr (Ponca::ProvidesScale<typename PyCo::ComputeObject::NeighborFilter>)
    {
        if (!radius)
            throw std::invalid_argument("The neighbor filter of this compute object weights neighbors with a scale: "
                                        "a radius must be given, even with k");
    }
    else if (radius && k)
        throw std::invalid_argument("The neighbor filter of this compute object does not weight neighbors with a "
                                    "scale: the radius would be ignored with k, do not give it");

    const std::array<size_t, 1> shape{centers.shape(0)};
    const auto toArray = [&](auto value) {
        return broadcastTo(value, shape, centers.device_type(), centers.device_id());
    };

    const Scalar* radiusValue = radius ? std::get_if<Scalar>(&*radius) : nullptr;
    const RadiusArray radii   = !radius       ? RadiusArray(toArray(Scalar(0)))
                                : radiusValue ? RadiusArray(toArray(*radiusValue))
                                              : std::get<RadiusArray>(*radius);

    const int* kValue = k ? std::get_if<int>(&*k) : nullptr;
    if (kValue && *kValue < 1)
        throw std::invalid_argument("k must be at least 1");
    const IndexArray knn = !k ? IndexArray() : kValue ? IndexArray(toArray(*kValue)) : std::get<IndexArray>(*k);

    self.setNeighborFilter(centers, radii, knn, normals);
}

/**
 * \brief Runs computeWithIds on a neighbor query
 *
 * Neighbors are not gathered, as it would require dynamic allocations on the device:
 * the query is run again on each pass instead.
 */
template <typename Co, typename Tree, typename Query>
PONCA_MULTIARCH Ponca::FIT_RESULT ComputeOnQuery(Co& co, const Tree& tree, Query&& neighbors)
{
    if constexpr (SupportsDevice<Co>)
        return co.computeWithIds(neighbors, tree.points());
    else
    {
        // Host-only objects (such as CNC) expect STL-like containers.
        // begin() runs the search, and must be called before end(): std::copy(begin(), end())
        // does not guarantee this order, a range-based for loop does.
        std::vector<int> indices;
        for (int idx : neighbors)
            indices.push_back(idx);
        return co.computeWithIds(indices, std::span(tree.points(), tree.pointCount()));
    }
}

/**
 * \brief Perform the compute method on a point cloud
 */
struct PerformRawCloudComputation
{
    /**
     * \tparam Co The compute obejct to perform the compute method on
     *
     * \param co The compute object
     * \param cloud The view of the point cloud
     * \param i Index into the filter list
     * \param radius Radius of the filter (unused, the filter holds it if it needs it)
     */
    template <typename Co, typename Cloud, typename Scalar>
    PONCA_MULTIARCH Ponca::FIT_RESULT operator()(Co& co, const Cloud& cloud, unsigned int i, Scalar radius) const
    {
        return co.compute(cloud.begin(), cloud.end());
    }
};

/**
 * \brief Perform the compute method on the neighbors of the filter centers, found with a KDTree: the k nearest
 * neighbors when k is given, the neighbors within the radius otherwise
 */
struct PerformKDTreeComputation
{
    /**
     * Number of neighbors of each filter, no data for range queries (see PyComputeObject::filterKnn)
     */
    DeviceArrayView<int> knn;

    /**
     * \tparam Co The compute obejct to perform the compute method on
     *
     * \param co The compute object
     * \param tree The view of the kdtree
     * \param i Index into the filter list
     * \param radius Radius of the filter, which it may not provide (see Ponca::ProvidesScale)
     */
    template <typename Co, typename Tree, typename Scalar>
    PONCA_MULTIARCH Ponca::FIT_RESULT operator()(Co& co, const Tree& tree, unsigned int i, Scalar radius) const
    {
        const auto center = co.getNeighborFilter().frame().center();
        if (knn.data == nullptr)
            return ComputeOnQuery(co, tree, tree.rangeNeighbors(center, radius));

        // Bounds are checked on the python side: this only avoids out of bounds accesses
        const int k = *(knn.data + i * knn.stride[0]);
        if (k < 1 || k > int(Tree::Traits::MAX_KNN_SIZE) || k > int(tree.sampleCount()))
            return Ponca::FIT_RESULT::UNDEFINED;
        return ComputeOnQuery(co, tree, tree.kNearestNeighbors(center, k));
    }
};

/**
 * \brief Functor calling ExtractComputation
 *
 * Unlike a pointer to ExtractComputation, it can be called from device code.
 */
struct ExtractComputationFunctor
{
    template <typename CO, typename Scalar>
    PONCA_MULTIARCH void operator()(size_t id, CO& object, size_t i, const DeviceArrayView<Scalar>& in,
                                    DeviceArrayView<Scalar>& out) const
    {
        ExtractComputation<CO>(id, object, i, in, out);
    }
};

/**
 * \brief Performs the computation
 *
 * \param self The instance of the object
 * \param cloud The point cloud
 */
template <typename PyCo, typename Cloud>
auto computeRawPointCloud(PyCo& self, const Cloud& cloud)
{
    if (self.filterKnn().is_valid())
        throw std::invalid_argument("k nearest neighbors queries (k given to setNeighborFilter) require a KDTree");

    return self.compute(cloud, PerformRawCloudComputation{}, ExtractComputationFunctor{});
}

/**
 * \brief Performs the computation
 *
 * \param self The instance of the object
 * \param cloud The point cloud
 */
template <typename PyCo, typename PyKDTree>
auto computeKDTree(PyCo& self, const PyKDTree& cloud)
{
    // Without k, the view has no data: range queries are performed
    const auto& k  = self.filterKnn();
    const auto knn = k.is_valid() ? DeviceArrayView<int>(nb::ndarray<int>(k)) : DeviceArrayView<int>();
    return self.compute(cloud, PerformKDTreeComputation{knn}, ExtractComputationFunctor{});
}

/**
 * \brief Binds all compute object given by factories
 *
 * \tparam P The point type. Should be compatible with PyPoncaPointCloud
 * \tparam NF The neighbor filter
 * \tparam Diff The type of differentiation
 */
template <typename PointCloud, typename _NF, Ponca::DiffType Diff>
void RegisterComputeObjects(nb::module_& m, std::set<std::string>& list)
{
    using P       = typename PointCloud::Point;
    using Scalar  = typename P::Scalar;
    using NF      = typename _NF::NF;
    using Factory = Ponca::Factory<P, NF, Diff>;

    // List of types that are not directly templated on filters
    const std::vector<std::string> nonTemplatedFilterTypes = {"CNC"};

#ifdef __CUDACC__
    const bool cudaAvailable = true;
#else
    const bool cudaAvailable = false;
#endif

    // General properties
    Factory::foreach ([&](const auto& x) {
        using T    = decltype(x.object);
        using PyCo = PyComputeObject<T, SupportsDevice<T>>;

        std::string basename = x.name;
        basename.erase(std::remove(basename.begin(), basename.end(), ' '), basename.end());

        // Search if the current type is "not templated on filter".
        bool found = false;
        for (const auto& mark : nonTemplatedFilterTypes)
            found = found || (basename.find(mark) != std::string::npos);

        // Check for existing types. It turns out some of the type within the factory
        // may not be templated on _NF, which leads to duplicates.
        // For now, this is handled here:
        nb::handle existing = nb::type<PyCo>();
        if (existing.is_valid())
        {
            // Let's hope that code whose code goes into the if-statement never reaches
            // master branch and the user :)
            if (!found)
                throw std::runtime_error("Type for " + basename + " algready registerd (" +
                                         std::string(typeid(T).name()) + ")");
            else
                return; // Return early to avoid registering the new type again
        }

        const std::string newname = basename + PointCloud::PointName + (found ? "" : _NF::name);
        auto pyco                 = nb::class_<PyCo>(m, newname.c_str());
        pyco.def(nb::init<>());

        pyco.def("setNeighborFilter", &setNeighborFilter<PyCo>, nb::arg("centers"), nb::arg("radius").none(),
                 nb::arg("k").none(), nb::arg("normal").none());
        pyco.def("addComputation", &addComputation<PyCo>, nb::arg("id"), nb::arg("data").none());
        pyco.def("compute", &computeRawPointCloud<PyCo, PointCloud>);
        pyco.def("compute", &computeKDTree<PyCo, PyKDTree<PointCloud>>);
        pyco.attr("isCudaAvailable") = SupportsDevice<T> && cudaAvailable;

        list.insert(basename);
    });
}

template <typename Scalar, unsigned int Dim, template <class> class NF>
void RegisterComputeObjects(nb::module_& m, std::set<std::string>& list)
{
    using namespace Ponca;
    using PointCloud = PyPointCloud<Scalar, Dim>;
    using Point      = typename PointCloud::Point;

    RegisterComputeObjects<PointCloud, NF<Point>, Ponca::FitSpaceDer>(m, list);
}

template <typename Scalar, unsigned int Dim>
void RegisterComputeObjects(nb::module_& m, std::set<std::string>& list)
{
    RegisterComputeObjects<Scalar, Dim, SWFilter>(m, list);
    RegisterComputeObjects<Scalar, Dim, CWFilter>(m, list);
    RegisterComputeObjects<Scalar, Dim, NWFilter>(m, list);
}

template <typename Scalar>
void RegisterComputationResult(nb::module_& m)
{
    const std::string computationResultName = "ComputationResults" + MangleType<Scalar>();

    auto result = nb::class_<ComputationResults<Scalar>>(m, computationResultName.c_str());
    result.def_rw("fitStatus", &ComputationResults<Scalar>::fitStatus, nb::rv_policy::reference);
    result.def_rw("results", &ComputationResults<Scalar>::results, nb::rv_policy::reference);
}

/**
 * \brief Register all instances of ComputeObjects
 *
 * \param m The module to register instances within
 */
void RegisterFitting(nb::module_& m, nb::module_& internal)
{
    // Due to registry, this is not moved to another location
    std::set<std::string> computeObjectList;
    RegisterComputeObjects<double, 2>(m, computeObjectList);
    RegisterComputeObjects<double, 3>(m, computeObjectList);
    RegisterComputeObjects<float, 2>(m, computeObjectList);
    RegisterComputeObjects<float, 3>(m, computeObjectList);

    RegisterComputationResult<float>(m);
    RegisterComputationResult<double>(m);

    RegisterComputations(m);

    m.attr("ComputeObjectList") = nb::cast(computeObjectList);

    // We do not bind need_other_pass or conflict found as the user has no way
    // to act on this...
    nb::enum_<Ponca::FIT_RESULT>(m, "FitResult", nb::is_arithmetic())
        .value("STABLE", Ponca::FIT_RESULT::STABLE)
        .value("UNSTABLE", Ponca::FIT_RESULT::UNSTABLE)
        .value("UNDEFINED", Ponca::FIT_RESULT::UNDEFINED)
        .export_values();
}
