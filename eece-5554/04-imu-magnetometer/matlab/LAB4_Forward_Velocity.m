clear all;
close all;

% Load GPS data
gps_data = readtable('gps.csv');
utm_easting = gps_data.utm_easting;
utm_northing = gps_data.utm_northing;
altitude = gps_data.altitude;

% Load IMU data
imu_data = readtable('imu.csv');
gyroX = imu_data.angular_velocity_x;
gyroY = imu_data.angular_velocity_y;
gyroZ = imu_data.angular_velocity_z;
qW = imu_data.orientation_w;
qX = imu_data.orientation_x;
qY = imu_data.orientation_y;
qZ = imu_data.orientation_z;

% Fix Time for GPS
GPS_t = gps_data.timestamp_sec - gps_data.timestamp_sec(1);
% Fix Time for IMU
IMU_t = imu_data.timestamp_sec - imu_data.timestamp_sec(1);

% Quaternion to Euler
eul = quat2eul([qW qX qY qZ]); % input is wxyz, output is zyx
roll_from_IMU = eul(:,3);
pitch_from_IMU = eul(:,2);
yaw_from_IMU = eul(:,1);

% Plotting UTM data
figure(1)
plot3(utm_easting, utm_northing, GPS_t, '-o');
xlabel('UTM Easting (m)');
ylabel('UTM Northing (m)');
zlabel('Time (s)');
title('Easting vs Northing vs Time');
grid on;

% Plotting Orientation from IMU
figure(2)
hold on
scatter(IMU_t, roll_from_IMU, 'r.');
scatter(IMU_t, pitch_from_IMU, 'b.');
scatter(IMU_t, yaw_from_IMU, 'g.');
xlabel('Time (s)');
ylabel('Orientation (rad)');
legend({'Roll', 'Pitch', 'Yaw'}, 'Location', 'east');
title("Orientation vs Time");
hold off;

% Plotting Angular Velocity
figure(3)
hold on
scatter(IMU_t, gyroX, 'r.');
scatter(IMU_t, gyroY, 'b.');
scatter(IMU_t, gyroZ, 'g.');
xlabel('Time (s)');
ylabel('Angular Velocity (rad/s)');
legend({'GyroX', 'GyroY', 'GyroZ'}, 'Location', 'east');
title("Angular Velocity vs Time");
hold off;

% Magnetic Field Data
magX = imu_data.magnetic_field_x;
magY = imu_data.magnetic_field_y;
magZ = imu_data.magnetic_field_z;

% Plotting Magnetic Flux
figure(4)
hold on
scatter(IMU_t, magX, 'r.');
scatter(IMU_t, magY, 'b.');
scatter(IMU_t, magZ, 'g.');
xlabel('Time (s)');
ylabel('Magnetic Fluctuation (Teslas)');
legend({'MagX', 'MagY', 'MagZ'}, 'Location', 'east');
title("Mag Flux vs Time");
hold off;

% CALCULATING FORWARD VELOCITY
% Velocity from GPS
EastVel = [];
for i = 2:length(utm_easting)
    deltaX = utm_easting(i) - utm_easting(i-1);
    deltaT = GPS_t(i) - GPS_t(i-1); % these should all be ~1 s
    instVel = deltaX / deltaT;
    EastVel = [EastVel; instVel];
end

NorthVel = [];
for i = 2:length(utm_northing)
    deltaY = utm_northing(i) - utm_northing(i-1);
    deltaT = GPS_t(i) - GPS_t(i-1); % these should all be ~1 s
    instVel = deltaY / deltaT;
    NorthVel = [NorthVel; instVel];
end

vel_from_GPS = sqrt(EastVel.^2 + NorthVel.^2);

% Velocity from linear acceleration
velX_from_accX = cumtrapz(IMU_t, imu_data.linear_acceleration_x); % Integration of acceleration

% Best Fit Line for IMU velocity
x = IMU_t; % Time vector for IMU
y = velX_from_accX; % Velocity from IMU

% Fit a polynomial to the data
coefficients = polyfit(x, y, 2); % Fit a 2nd degree polynomial
yFit = polyval(coefficients, x); % Evaluate the polynomial at the same x-values

% Calculate yDiff
yDiff = y - yFit; % This should now work without size issues

% Existing code...

% Extract linear acceleration data
accX = imu_data.linear_acceleration_x; % Acceleration in X direction
accY = imu_data.linear_acceleration_y; % Acceleration in Y direction
accZ = imu_data.linear_acceleration_z; % Acceleration in Z direction

% Plotting Linear Acceleration vs Time for accX, accY, accZ
figure(12) % Create a new figure for linear acceleration
hold on
scatter(IMU_t, accX, 'r.', 'DisplayName', 'accX'); % Plot linear acceleration in X
scatter(IMU_t, accY, 'b.', 'DisplayName', 'accY'); % Plot linear acceleration in Y
scatter(IMU_t, accZ, 'g.', 'DisplayName', 'accZ'); % Plot linear acceleration in Z
xlabel('Time (s)'); % Label for the x-axis
ylabel('Linear Acceleration (m/s^2)'); % Label for the y-axis
title(' Linear Acceleration vs Time'); % Title for the plot
legend('show'); % Show legend to identify each component
grid on; % Add grid for better readability
hold off;

% Continue with the rest of your existing code...

% ... [Your existing code continues here] ...
% Comparison of Velocities
figure(5)
hold on    
scatter(GPS_t(2:length(GPS_t)), vel_from_GPS, 'b.');
scatter(IMU_t, velX_from_accX, 'r.');
plot(x, yFit, '--', 'LineWidth', 1); % Plot fitted line
xlabel('Time (s)'); ylabel('Velocity (m/s)');
legend({'Vel from GPS', 'Vel from IMU', 'IMU Vel Line of Best Fit'}, 'Location', 'east');
title("Velocity vs Time (before adjustment)");
hold off


% Correction Attempt 1
figure(6)
hold on    
scatter(GPS_t(2:length(GPS_t)), vel_from_GPS, 'b.');
scatter(IMU_t, yDiff, 'r.');
xlabel('Time (s)'); ylabel('Velocity (m/s)');
legend({'Vel from GPS', 'Corrected Vel from IMU'}, 'Location', 'east');
title("Velocity vs Time");
hold off

% ADJUSTING ACCELERATION DATA ATTEMPT 2
% Smooth accX
window = 200;
accX_smooth = smoothdata(imu_data.linear_acceleration_x, 'movmean', window);

figure(7)
hold on
scatter(IMU_t, imu_data.linear_acceleration_x, 'r.');
scatter(IMU_t, accX_smooth, 'b.');
xlabel('Time (s)'); ylabel('Linear Acceleration (m/s^2)');
legend({'accX', 'accX Smooth'}, 'Location', 'east');
title("Linear Acceleration vs Time");
hold off

% Velocity from linear acceleration (smoothed)
velX_from_smooth_accX = cumtrapz(IMU_t, accX_smooth);

% Best Fit Line for smoothed IMU velocity
x = IMU_t;
y = velX_from_smooth_accX;

% Fit a polynomial to the data
coefficients = polyfit(x, y, 2); % Fit a 2nd degree polynomial
yFit = polyval(coefficients, x); % Evaluate the polynomial at the same x-values

% Ensure y and yFit are column vectors
y = y(:); % Convert y to a column vector
yFit = yFit(:); % Convert yFit to a column vector

% Calculate yDiff without transposing yFit
yDiff = y - yFit; % This should work without size issues

% Comparison of Velocities (smoothed)
figure(8)
hold on    
scatter(GPS_t(2:length(GPS_t)), vel_from_GPS, 'b.');
scatter(IMU_t, yDiff, 'r.');
xlabel('Time (s)'); ylabel('Velocity (m/s)');
legend({'Vel from GPS', 'Corrected Vel from IMU'}, 'Location', 'east');
title("Velocity vs Time");
hold off

% ADJUSTING ACCELERATION DATA ATTEMPT 2.5
% Adjust to Mean
accXMean = mean(imu_data.linear_acceleration_x);
accX2 = imu_data.linear_acceleration_x - accXMean;

% Velocity from linear acceleration (adjusted to mean)
velX_from_accX2 = cumtrapz(IMU_t, accX2);

% Comparison of Velocities (adjusted to mean)
figure(9)
hold on    
scatter(GPS_t(2:length(GPS_t)), vel_from_GPS, 'b.');
scatter(IMU_t, velX_from_accX2, 'r.');
xlabel('Time (s)'); ylabel('Velocity (m/s)');
legend({'Vel from GPS', 'Corrected Vel from IMU'}, 'Location', 'east');
title("Velocity vs Time");
hold off

% ADJUSTING ACCELERATION DATA ATTEMPT 3
accX3 = accX_smooth;
frameLength = 40;

movFrame = [];
for i = 1:frameLength
    movFrame = [movFrame; accX3(i)];
end

displacement = mean(movFrame); % start at acc = 0
for i = 1:frameLength
    accX3(i) = accX3(i) - displacement;
end

for i = frameLength + 1:length(accX3)
    accX3(i) = accX3(i) - displacement;
    
    instMean = mean(movFrame);
    instStd = std(movFrame);
    
    if instStd < 0.001
        %disp("from "+(i-frameLength)+" to "+i+": "+instMean);
        displacement = displacement + instMean;
        accX3(i-frameLength:i-1) = zeros([frameLength 1]);
    end    
    
    movFrame(1) = [];
    movFrame = [movFrame; accX3(i)];
end

% Velocity from linear acceleration (adjusted to mean and filtered)
velX_from_accX3 = cumtrapz(IMU_t, accX3);

figure(10)
hold on
scatter(IMU_t, imu_data.linear_acceleration_x, 'r.');
scatter(IMU_t, accX3, 'b.');
xlabel('Time (s)'); ylabel('Linear Acceleration (m/s^2)');
legend({'accX', 'accX flatt'}, 'Location', 'east');
title("Linear Acceleration vs Time");
hold off

figure(11)
hold on    
scatter(GPS_t(2:length(GPS_t)), vel_from_GPS, 'r.');
scatter(IMU_t, velX_from_accX3, 'b.');
xlabel('Time (s)'); ylabel('Velocity (m/s)');
legend({'Vel from GPS', 'Corrected Vel from IMU'}, 'Location', 'east');
title("Velocity vs Time (" + frameLength + " datapoint window)");
hold off



