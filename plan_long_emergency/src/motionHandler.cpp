#include <plan_long_emergency/motionHandler.hpp>
#include <algorithm>

brakingSystem::MotionHandler::MotionHandler() : Node("plan_long_emergency")
{
    this->declare_parameter<std::string>("input_topic_ego", "ego");
    this->declare_parameter<std::string>("input_topic_scenario", "plan/strategy");
    this->declare_parameter<std::string>("input_topic_target_space", "plan/target_space");
    this->declare_parameter<std::string>("output_topic_trajectory", "plan/longEmergency/trajectory");
    this->declare_parameter<double>("safety_distance", 10.0);

    std::string inputTopicEgo, inputTopicScenario, inputTopicTargetSpace, outputTopicTrajectory;

    this->get_parameter("input_topic_ego", inputTopicEgo);
    this->get_parameter("input_topic_scenario", inputTopicScenario);
    this->get_parameter("input_topic_target_space", inputTopicTargetSpace);
    this->get_parameter("output_topic_trajectory", outputTopicTrajectory);
    this->get_parameter("safety_distance", safety_distance);

    m_subScenario_ = this->create_subscription<tier4_planning_msgs::msg::Scenario>(
        inputTopicScenario, 1, std::bind(&MotionHandler::scenarioCallback, this, std::placeholders::_1));

    m_subEgo_ = this->create_subscription<crp_msgs::msg::Ego>(
        inputTopicEgo, 1, std::bind(&MotionHandler::egoCallback, this, std::placeholders::_1));

    m_subTargetSpace_ = this->create_subscription<crp_msgs::msg::TargetSpace>(
        inputTopicTargetSpace, 1, std::bind(&MotionHandler::targetSpaceCallback, this, std::placeholders::_1));

    m_pubTrajectory_ = this->create_publisher<autoware_planning_msgs::msg::Trajectory>(
        outputTopicTrajectory, 1);

    m_current_scenario_ = "NO_ACTION";

    trajectoryCalculator = new brakingSystem::TrajectoryCalculation(safety_distance);
    
    m_current_velocity_ = 0.0; 
    m_current_acceleration_ = 0.0;

    RCLCPP_INFO(this->get_logger(), "Plan_long_emergency node has been started.");
}

void brakingSystem::MotionHandler::scenarioCallback(const tier4_planning_msgs::msg::Scenario::SharedPtr msg)
{
    // Only track the current scenario here - trajectory publishing is handled
    // exclusively by targetSpaceCallback (it already covers NO_ACTION/WARNING
    // via the simple-advance path), so this callback must not publish too, or
    // the two callbacks race on the same output topic.
    if (m_current_scenario_ != msg->current_scenario) {
        m_current_scenario_ = msg->current_scenario;
        RCLCPP_INFO(this->get_logger(), "Strategy changed to: %s", m_current_scenario_.c_str());
    }
}

void brakingSystem::MotionHandler::egoCallback(const crp_msgs::msg::Ego::SharedPtr msg)
{   
    m_current_velocity_ = msg->twist.twist.linear.x;
    m_current_acceleration_ = msg->accel.accel.linear.x;
}

void brakingSystem::MotionHandler::targetSpaceCallback(const crp_msgs::msg::TargetSpace::SharedPtr msg)
{
    // scenario check
    bool is_emergency = 
        (m_current_scenario_ == "LONG_EMERGENCY_AVOID" || m_current_scenario_ == "LONG_EMERGENCY_IMPACT");
        
    if (is_emergency) {
        RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000, 
        "Obstacle detected! Object count: %zu", msg->relevant_objects.size());
    }

    double ego_v = m_current_velocity_; 
    double ego_a = m_current_acceleration_;

    // empty object-list risk assesment, if empty just advance
    if (msg->relevant_objects.empty())
    {
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000, "No relevant objects");

        autoware_planning_msgs::msg::Trajectory traj;
        traj.header = msg->header;

        std::vector<std::vector<double>> trajectory = {
            {0.0, 0.0, ego_v},
            {1.0, 0.0, ego_v}
        };

        
        for (const auto &p : trajectory)
        {
            autoware_planning_msgs::msg::TrajectoryPoint tp;
            tp.pose.position.x = p[0];
            tp.pose.position.y = p[1];
            tp.longitudinal_velocity_mps = p[2];
            traj.points.push_back(tp);
        }

        m_replanning_needed_ = false;
        m_planning_distance_ = 0.0f;

        m_pubTrajectory_->publish(traj);
        return;
    }
            
    if (is_emergency)
    {
        if (m_replanning_needed_)
        {
            // getting information about the object from BP
            const auto &obj = msg->relevant_objects[0];

            double obj_x = msg->target_pose.pose.position.x;
            double obj_y = msg->target_pose.pose.position.y;

            double obj_v = obj.kinematics.initial_twist_with_covariance.twist.linear.x;
            double obj_a = obj.kinematics.initial_acceleration_with_covariance.accel.linear.x;

            if (std::abs(obj_v) < 0.001) obj_v = 0.0;
            if (std::abs(obj_a) < 0.001) obj_a = 0.0;

            RCLCPP_INFO(this->get_logger(), "Object at X: %f, Y: %f", obj_x, obj_y);

            constexpr double kMinTargetDistance = 1.0; // m
            if (obj_x - safety_distance < kMinTargetDistance)
            {
                // Az akadály már a biztonsági távolságon belül van: a pályaszámítás
                // ilyenkor értelmetlen (negatív t_c), ezért azonnali megállást kérünk.
                RCLCPP_WARN(this->get_logger(),
                    "Object at %.2f m is inside the safety distance (%.2f m) - requesting stop.",
                    obj_x, safety_distance);
                m_trajectory = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};
            }
            else
            {
                m_trajectory = trajectoryCalculator->calcTrajectory(
                    obj_x,
                    obj_v,
                    obj_a,
                    ego_v,
                    ego_a);
            }
            m_last_plan_time_ = this->now();   
                m_replanning_needed_ = false;
                m_planning_distance_ = 0.0f;
        }
        else{
            // A megtett utat a TÉNYLEGES eltelt idővel integráljuk (nem feltételezett
            // 50 Hz-cel), különben a pálya elcsúszik a valós mozgáshoz képest.
            const rclcpp::Time now = this->now();
            const double dt = std::clamp((now - m_last_plan_time_).seconds(), 0.0, 0.2);
            m_planning_distance_ += dt * ego_v;
            m_last_plan_time_ = now;
        }

    } 
    else 
    {   
        // normal advance
        m_trajectory = {
        {0.0, 0.0, ego_v},
        {1.0, 0.0, ego_v}
        }; 
        m_replanning_needed_ = true;
        m_planning_distance_ = 0.0f;         
    }

    // convert to ros message
    autoware_planning_msgs::msg::Trajectory trajectory_msg;
    trajectory_msg.header = msg->header;

    for (const auto &p : m_trajectory)
    {
        autoware_planning_msgs::msg::TrajectoryPoint tp;

        if (p[0] >= m_planning_distance_)
        {
            tp.pose.position.x = p[0] - m_planning_distance_;
            tp.pose.position.y = p[1];
            tp.longitudinal_velocity_mps = p[2];

            trajectory_msg.points.push_back(tp);
        }        
    }

    // Ha az autó a terv végére ért, a pálya kiürülne - a controller ilyenkor az
    // aktuális sebességet küldené (a fék elengedése). Inkább a terv végső
    // sebességét tartjuk (álló akadálynál 0).
    if (trajectory_msg.points.empty() && is_emergency && !m_trajectory.empty())
    {
        autoware_planning_msgs::msg::TrajectoryPoint tp;
        tp.pose.position.x = 0.0;
        tp.pose.position.y = 0.0;
        tp.longitudinal_velocity_mps = m_trajectory.back()[2];
        trajectory_msg.points.push_back(tp);
    }

    // publish trajectory
    m_pubTrajectory_->publish(trajectory_msg);

    RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000, "Published trajectory");
}

int main(int argc, char * argv[])
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<brakingSystem::MotionHandler>());
  rclcpp::shutdown();
  return 0;
}