clear all;
close all;

% Load GPS data
gps_data = readtable('gps.csv');
utm_easting = gps_data.utm_easting;
utm_northing = gps_data.utm_northing;
altitude = gps_data.altitude;

% Load IMU data
imu_data = readtable('imu.csv');
gyroZ = imu_data.angular_velocity_z; % Use only gyroZ for yaw rate
accX = imu_data.linear_acceleration_x; % Acceleration in X direction
accY = imu_data.linear_acceleration_y; % Acceleration in Y direction

% Fix Time for GPS
GPS_t = gps_data.timestamp_sec - gps_data.timestamp_sec(1);
% Fix Time for IMU
IMU_t = imu_data.timestamp_sec - imu_data.timestamp_sec(1);

% Integrate acceleration to get velocity
velX = cumtrapz(IMU_t, accX); % Velocity in X
velY = cumtrapz(IMU_t, accY); % Velocity in Y

% Integrate velocity to get displacement
dispX = cumtrapz(IMU_t, velX); % Displacement in X
dispY = cumtrapz(IMU_t, velY); % Displacement in Y

% Compute angular velocity (omega) in rad/s
omega = gyroZ; % Assuming gyroZ is the yaw rate

% Compute Ẋ and Ẏ
X_dot = velX; % Forward velocity in X
Y_dot = velY; % Forward velocity in Y

% Compute ωẊ
omega_X_dot = omega .* X_dot; % ωẊ

% Compute ÿobservation (ÿobs)
y_double_dot_observed = accY; % Assuming ÿobs is measured directly from the IMU

% Plot ωẊ and ÿobs together
figure(12)
hold on
plot(IMU_t, y_double_dot_observed, 'b.', 'DisplayName', 'ÿobs');
plot(IMU_t, omega_X_dot, 'r.', 'DisplayName', 'ωẊ');
xlabel('Time (s)');
ylabel('Acceleration (m/s²)');
legend('show');
title('Comparison of ωẊ and ÿobs');
grid on;
hold off;

% Estimate trajectory using heading from magnetometer
magX = imu_data.magnetic_field_x;
magY = imu_data.magnetic_field_y;

% Calculate heading (angle) from magnetometer
heading = atan2(magY, magX); % Yaw from magnetometer

% Rotate velocities according to heading
ve = velX .* cos(heading) - velY .* sin(heading); % East velocity
vn = velX .* sin(heading) + velY .* cos(heading); % North velocity

% Integrate to get trajectory
x_east = cumtrapz(IMU_t, ve); % Displacement in East
x_north = cumtrapz(IMU_t, vn); % Displacement in North

% Align starting points
x_east = x_east - x_east(1); % Adjust to start from zero
x_north = x_north - x_north(1); % Adjust to start from zero
utm_easting = utm_easting - utm_easting(1); % Adjust GPS data to start from zero
utm_northing = utm_northing - utm_northing(1); % Adjust GPS data to start from zero

% Calculate scaling factor
scale_factor = 0.13;

% Apply scaling factor to IMU trajectory
x_east_scaled = x_east * scale_factor;
x_north_scaled = x_north * scale_factor;

% Reverse the order of the red line data
utm_easting = utm_easting(end:-1:1);
utm_northing = utm_northing(end:-1:1);

% Plot estimated trajectory vs GPS trajectory
figure(13)
hold on
plot(utm_easting, utm_northing, 'r-', 'DisplayName', 'GPS Trajectory');
plot(x_east_scaled, x_north_scaled, 'b-', 'DisplayName', 'Estimated IMU Trajectory');
xlabel('Easting (m)');
ylabel('Northing (m)');
legend('show');
title('Estimated Trajectory vs GPS Trajectory with SF: 0.13');
grid on;
hold off;


% Interpolating GPS data to match IMU timestamps
%utm_easting_interp = interp1(gps_data.timestamp_sec, utm_easting, imu_data.timestamp_sec, 'linear', 'extrap');
%utm_northing_interp = interp1(gps_data.timestamp_sec, utm_northing, imu_data.timestamp_sec, 'linear', 'extrap');

% Calculate the distance between GPS and estimated IMU positions
%distances = sqrt((utm_easting_interp - x_east_scaled).^2 + (utm_northing_interp - x_north_scaled).^2);

% Display the distances
%disp('Distances:');
%disp(distances);

% Find the indices where the distance is less than 2 meters
%close_matches = find(distances < 2);

% Get the time intervals for these matches
%matching_time_intervals = IMU_t(close_matches);

% Check the number of matches and display them
%num_matches = length(close_matches);
%disp(['Number of matches within 2 meters: ', num2str(num_matches)]);

%if num_matches > 0
 %   disp('Matching time intervals (within 2 meters):');
  %  disp(matching_time_intervals);
%else
 %   disp('No matching time intervals found within 2 meters.');
%end