%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%{
File: AnalyzeIMUData.m

Desc: Create plots and print statistics on VN100 IMU error. 
This file shows error for the small sample size dataset. Short term
error not Allan Variance.

%}
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
clc; clear; close all;
dataRoot = fullfile(fileparts(mfilename('fullpath')), '..', 'data'); % folder with the input CSV (edit to point at your data)

% Open data saved in CSV file
csv_file_path = fullfile(dataRoot, '5m_imu_data.csv');
imu_data_table = readtable(csv_file_path);

% Check the columns in the table for reference
disp(imu_data_table.Properties.VariableNames);

% Convert CSV data into a struct format that's easy to plot 
imu_data = getIMUDataRelative(imu_data_table);

% Plot time series for each sensor and Euler angle
plotXYZ(imu_data.att, 'Orientation Output Error (Yaw, Pitch, Roll)');
plotXYZ(imu_data.gyro, 'Gyro Readings Error (Angular Velocity)');
plotXYZ(imu_data.accel, 'Accelerometer Readings Error');
plotXYZ(imu_data.magnetic, 'Magnetic Field Readings Error');  % New plot for magnetic field

% Create histogram plots for each sensor and Euler angle
plotHistogram(imu_data.att, 'Orientation Output Histogram (Yaw, Pitch, Roll)');
plotHistogram(imu_data.gyro, 'Gyro Readings Histogram');
plotHistogram(imu_data.accel, 'Accelerometer Readings Histogram');
plotHistogram(imu_data.magnetic, 'Magnetic Field Readings Histogram');  % New histogram for magnetic field

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%{
Func: getIMUData()
Desc: Convert MATLAB table type of IMU data into a struct with arrays 
that's a little nicer to work with.
Because in this lab we just care about the noise, subtract the first value 
off of each array to get the relative noise.
%}
function imu_data = getIMUDataRelative(imu_data_table)

% Get timing data
imu_data.sec = imu_data_table.timestamp_sec; % Use timestamp_sec
imu_data.sec = imu_data.sec - imu_data.sec(1); % Normalize time

% Get the quaternion data (4 values)
quat.X = imu_data_table.orientation_x;
quat.Y = imu_data_table.orientation_y;
quat.Z = imu_data_table.orientation_z;
quat.S = imu_data_table.orientation_w;

% Use the built-in MATLAB quaternion type so we can convert back to Euler
q = quaternion(quat.S, quat.X, quat.Y, quat.Z);

% Convert back to Euler angles paying attention to the ordering
euler_angles = quat2eul(q, 'ZYX'); 

imu_data.att.X = euler_angles(:,3);
imu_data.att.X = imu_data.att.X - imu_data.att.X(1);
imu_data.att.Y = euler_angles(:,2);
imu_data.att.Y = imu_data.att.Y - imu_data.att.Y(1);
imu_data.att.Z = euler_angles(:,1);
imu_data.att.Z = imu_data.att.Z - imu_data.att.Z(1);
imu_data.att.units = 'deg';

% Get the 3 accelerometer outputs
imu_data.accel.X = imu_data_table.linear_acceleration_x; % Update with actual names
imu_data.accel.X = imu_data.accel.X - imu_data.accel.X(1); 
imu_data.accel.Y = imu_data_table.linear_acceleration_y; % Update with actual names
imu_data.accel.Y = imu_data.accel.Y - imu_data.accel.Y(1);
imu_data.accel.Z = imu_data_table.linear_acceleration_z; % Update with actual names
imu_data.accel.Z = imu_data.accel.Z - imu_data.accel.Z(1);
imu_data.accel.units = 'm/s^2';

% Get the 3 gyro outputs
imu_data.gyro.X = imu_data_table.angular_velocity_x; % Update with actual names
imu_data.gyro.X = imu_data.gyro.X - imu_data.gyro.X(1);
imu_data.gyro.Y = imu_data_table.angular_velocity_y; % Update with actual names
imu_data.gyro.Y = imu_data.gyro.Y - imu_data.gyro.Y(1);
imu_data.gyro.Z = imu_data_table.angular_velocity_z; % Update with actual names
imu_data.gyro.Z = imu_data.gyro.Z - imu_data.gyro.Z(1);
imu_data.gyro.units = 'rad/s';

% Get the 3 magnetic field outputs
imu_data.magnetic.X = imu_data_table.magnetic_field_x; % New entries for magnetic field
imu_data.magnetic.X = imu_data.magnetic.X - imu_data.magnetic.X(1);
imu_data.magnetic.Y = imu_data_table.magnetic_field_y; % New entries for magnetic field
imu_data.magnetic.Y = imu_data.magnetic.Y - imu_data.magnetic.Y(1);
imu_data.magnetic.Z = imu_data_table.magnetic_field_z; % New entries for magnetic field
imu_data.magnetic.Z = imu_data.magnetic.Z - imu_data.magnetic.Z(1);
imu_data.magnetic.units = 'uT';  % Assuming microteslas

end

%{
Plot 3-axis data in one line  
%}
function plotXYZ(data, title_str)

fprintf('%s Stats\n', title_str);
fprintf('--------------------------------------\n');
fprintf('MeanX: %f\n', mean(data.X)); 
fprintf('StdX : %f\n', std(data.X));
fprintf('--------------------------------------\n');
fprintf('MeanY: %f\n', mean(data.Y)); 
fprintf('StdY : %f\n', std(data.Y));
fprintf('--------------------------------------\n');
fprintf('MeanZ: %f\n', mean(data.Z)); 
fprintf('StdZ : %f\n', std(data.Z));
fprintf('--------------------------------------\n\n\n');

figure()
subplot(3, 1, 1)
plot(data.X)
title(title_str)
xlabel('Sample')
ylabel(data.units)
legend('X')
hold on

subplot(3, 1, 2)
plot(data.Y, 'g')
xlabel('Sample')
ylabel(data.units)
legend('Y')
hold on

subplot(3, 1, 3)
plot(data.Z, 'r')
xlabel('Sample')
legend('Z')
ylabel(data.units)

end

%{
Plot histogram for each axis
%}
function plotHistogram(data, title_str)

figure();
subplot(3, 1, 1);
histogram(data.X, 'Normalization', 'pdf');
title([title_str ' (X)']);
xlabel(data.units);
ylabel('Probability Density');

subplot(3, 1, 2);
histogram(data.Y, 'Normalization', 'pdf');
title([title_str ' (Y)']);
xlabel(data.units);
ylabel('Probability Density');

subplot(3, 1, 3);
histogram(data.Z, 'Normalization', 'pdf');
title([title_str ' (Z)']);
xlabel(data.units);
ylabel('Probability Density');

end
