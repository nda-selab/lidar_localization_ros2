#include <lidar_localization/lidar_localization_component.hpp>

#include <cassert>
#include <chrono>
#include <future>
#include <thread>

namespace
{
class BlockingTargetRegistration : public pcl::Registration<pcl::PointXYZI, pcl::PointXYZI>
{
public:
  std::promise<void> entered;
  std::promise<void> resume;
  std::future<void> resumed = resume.get_future();
  int target_updates{0};

  void setInputTarget(const PointCloudTargetConstPtr & cloud) override
  {
    ++target_updates;
    if (target_updates == 1) {
      entered.set_value();
      resumed.wait();
    }
    pcl::Registration<pcl::PointXYZI, pcl::PointXYZI>::setInputTarget(cloud);
  }

protected:
  void computeTransformation(PointCloudSource &, const Matrix4 &) override {}
};

class BlockingAlignment : public pcl::Registration<pcl::PointXYZI, pcl::PointXYZI>
{
public:
  std::promise<void> entered;
  std::promise<void> resume;
  std::future<void> resumed = resume.get_future();
  float observed_seed_x{0.0f};

protected:
  void computeTransformation(PointCloudSource &, const Matrix4 & guess) override
  {
    entered.set_value();
    resumed.wait();
    observed_seed_x = guess(0, 3);
    final_transformation_ = guess;
    converged_ = true;
  }
};

void check_retry_seed_snapshot()
{
  PCLLocalization node(rclcpp::NodeOptions{});
  node.initializeParameters();
  auto backend = std::make_shared<BlockingAlignment>();
  node.pcl_registration_ = backend;
  node.registration_ = backend.get();
  node.use_local_map_crop_ = false;
  pcl::PointCloud<pcl::PointXYZI>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZI>());
  pcl::PointXYZI point;
  point.x = point.y = point.z = point.intensity = 0.0f;
  cloud->push_back(point);
  backend->setInputTarget(cloud);
  backend->setInputSource(cloud);
  node.last_accepted_pose_matrix_ = Eigen::Matrix4f::Identity();
  node.last_accepted_pose_matrix_(0, 3) = 1.0f;
  lidar_localization::AlignmentAttempt attempt;
  std::thread scan([&]() {
    auto state = node.callback_state_coordinator_.lockState();
    attempt = node.runAlignmentAttempt(
      node.last_accepted_pose_matrix_, node.last_accepted_pose_matrix_, 1.0,
      state, node.callback_state_coordinator_.initialPoseGeneration());
  });
  backend->entered.get_future().wait();
  auto reset = std::async(std::launch::async, [&]() {
    auto state = node.callback_state_coordinator_.lockState();
    node.last_accepted_pose_matrix_(0, 3) = 9.0f;
    node.callback_state_coordinator_.advanceInitialPoseGeneration();
  });
  const bool responsive = reset.wait_for(std::chrono::seconds(2)) ==
    std::future_status::ready;
  backend->resume.set_value();
  scan.join();
  reset.get();
  assert(responsive);
  assert(backend->observed_seed_x == 1.0f);
  assert(!attempt.target_ready);
  assert(node.last_accepted_pose_matrix_(0, 3) == 9.0f);
}

void check_target_rebuild(bool reset_initial_pose)
{
  PCLLocalization node(rclcpp::NodeOptions{});
  node.initializeParameters();
  auto backend = std::make_shared<BlockingTargetRegistration>();
  node.pcl_registration_ = backend;
  node.registration_ = backend.get();
  node.registration_method_ = "NDT_OMP";
  node.use_local_map_crop_ = true;
  node.local_map_radius_ = 10.0;
  node.local_map_min_points_ = 1;
  node.local_map_update_distance_ = 2.0;
  node.full_map_cloud_ptr_.reset(new pcl::PointCloud<pcl::PointXYZI>());
  pcl::PointXYZI point;
  point.x = point.y = point.z = point.intensity = 0.0f;
  node.full_map_cloud_ptr_->push_back(point);
  const Eigen::Matrix4f center = Eigen::Matrix4f::Identity();
  bool ready = false;
  std::thread scan([&]() {
    auto state = node.callback_state_coordinator_.lockState();
    const auto generation = node.callback_state_coordinator_.initialPoseGeneration();
    ready = node.setInputTargetForPose(center, state, generation);
    assert(state.owns_lock());
  });
  backend->entered.get_future().wait();
  auto timer_and_reset = std::async(std::launch::async, [&]() {
    // The real timer must be able to acquire state while setInputTarget is blocked.
    node.timerPublishPose();
    if (reset_initial_pose) {
      auto state = node.callback_state_coordinator_.lockState();
      node.callback_state_coordinator_.advanceInitialPoseGeneration();
      node.local_map_target_cached_ = false;
    }
  });
  const bool responsive = timer_and_reset.wait_for(std::chrono::seconds(2)) ==
    std::future_status::ready;
  backend->resume.set_value();
  scan.join();
  timer_and_reset.get();
  assert(responsive);
  assert(ready == !reset_initial_pose);
  assert(node.local_map_target_cached_ == !reset_initial_pose);
  assert(backend->getInputTarget()->size() == 1);

  // A reset must force a new target; otherwise the completed target is reused.
  auto state = node.callback_state_coordinator_.lockState();
  const bool next_ready = node.setInputTargetForPose(
    center, state, node.callback_state_coordinator_.initialPoseGeneration());
  assert(next_ready);
  assert(node.local_map_target_cached_);
  assert(backend->target_updates == (reset_initial_pose ? 2 : 1));
}
}  // namespace

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  check_retry_seed_snapshot();
  check_target_rebuild(false);
  check_target_rebuild(true);
  rclcpp::shutdown();
}
