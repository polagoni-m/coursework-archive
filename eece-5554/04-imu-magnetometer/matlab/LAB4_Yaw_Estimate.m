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
figure(1)
plot3(utm_easting, utm_northing, GPS_t, '-o');
xlabel('UTM Easting (m)');
ylabel('UTM Northing (m)');
zlabel('Time (s)');
title('Easting vs Northing vs Time');
grid on;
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
% Assuming magnetic fields are in the IMU data
magX = imu_data.magnetic_field_x;
magY = imu_data.magnetic_field_y;
magZ = imu_data.magnetic_field_z;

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

% Hard-Iron and Soft-Iron Correction
Fs = 40; % Hz
tC = 1; % Start index for correction
tCF = length(magX);

% HI and SI data correction
bHIX = mean(magX);
bHIY = mean(magY);
magHI = [transpose(magX)-bHIX; transpose(magY)-bHIY];
bSI = eye(2); % No soft iron effect observed
magCor = bSI * magHI;
magCor = transpose(magCor);

% Plot Magnetic Flux after Correction
figure(5)
hold on
scatter(magX, magY, 'r.');
scatter(magCor(:,1), magCor(:,2), 'b.');
xlabel('Magnetic Fluctuation X-Axis (Teslas)');
ylabel('Magnetic Fluctuation Y-Axis (Teslas)');
legend({'Mag', 'MagCor'}, 'Location', 'east');
title("Mag Flux X-Axis vs Y-Axis (Corrected)");
grid on;
axis equal;
hold off;

% Calculate Yaw
yaw_from_mag = atan2(-magY, magX );
yaw_from_gyro = cumtrapz(IMU_t, gyroZ);

% Smooth Yaw from Magnetometer
window = 200;
yaw_from_mag_smooth = smoothdata(yaw_from_mag, 'movmean', window);

% Plot Yaw Angles
figure(12)
hold on
scatter(IMU_t, yaw_from_gyro, 'r.');
scatter(IMU_t, yaw_from_IMU, 'b.');
scatter(IMU_t, yaw_from_mag_smooth, 'g.');
xlabel('Time (s)');
ylabel('Orientation (rad)');
legend({'Gyro Yaw', 'IMU Yaw', 'Mag Yaw'}, 'Location', 'southeast');
title("Yaw vs Time");
hold off;

% Filter Yaw Data
FHpass = 0.15; % passband frequency between 0 and Fs/2
FLpass = 0.1;

% High-pass filter for Gyro Yaw
yaw_from_gyro_HP = highpass(yaw_from_gyro, FHpass, Fs);

% Low-pass filter for Mag Yaw
yaw_from_mag_LP = lowpass(yaw_from_mag_smooth, FLpass, Fs);

% Combine filtered Yaw data
yaw_comp_filter = yaw_from_gyro_HP + yaw_from_mag_LP;
yaw_comp_filter = wrapToPi(yaw_comp_filter);

% Plot Filtered Yaw Data
figure(15)
hold on
scatter(IMU_t, yaw_from_gyro_HP, 'r.');
scatter(IMU_t, yaw_from_mag_LP, 'b.');
scatter(IMU_t, yaw_comp_filter, 'g.');
scatter(IMU_t, yaw_from_IMU, 'r.');
xlabel('Time (s)');
ylabel('Orientation (rad)');
legend({'Gyro Yaw HP', 'Mag Yaw LP', 'Comp Filter Yaw', 'IMU Yaw'}, 'Location', 'east');
title("Yaw vs Time for FHpass " + FHpass + ", FLpass " + FLpass);
hold off;

% Plot Magnetometer Yaw & Yaw Integrated from Gyro
figure(16)
hold on
plot(IMU_t, yaw_from_mag_smooth, 'b-', 'LineWidth', 1.5);
plot(IMU_t, yaw_from_gyro, 'g-', 'LineWidth', 1.5);
xlabel('Time (s)');
ylabel('Orientation (rad)');
legend({'Mag Yaw Smooth', 'Gyro Yaw'}, 'Location', 'east');
title("Yaw vs Time - Magnetometer & Gyro");
grid on;
hold off;

% Plot LPF, HPF, and CF plots together
figure(17)
hold on
plot(IMU_t, yaw_from_mag_LP, 'r-', 'LineWidth', 1.5);
plot(IMU_t, yaw_from_gyro_HP, 'b-', 'LineWidth', 1.5);
plot(IMU_t, yaw_comp_filter, 'g-', 'LineWidth', 1.5);
xlabel ('Time (s)');
ylabel('Orientation (rad)');
legend({'Mag Yaw LP', 'Gyro Yaw HP', 'Comp Filter Yaw'}, 'Location', 'east');
title("LPF, HPF, and CF plots together");
grid on;
hold off;

% Plot Yaw from the Complementary filter & Yaw angle computed by the IMU together
figure(18)
hold on
plot(IMU_t, yaw_comp_filter, 'b-', 'LineWidth', 1.5);
plot(IMU_t, yaw_from_IMU, 'r-', 'LineWidth', 1.5);
xlabel('Time (s)');
ylabel('Orientation (rad)');
legend({'Comp Filter Yaw', 'IMU Yaw'}, 'Location', 'east');
title("Yaw from the Complementary filter & Yaw angle computed by the IMU together");
grid on;
hold off;





% Highpass Filtering
% Fpass = 150 mHz
% Fs = 40 Hz
% time = IMU_t
% signal = yaw_from_gyro_HP
% plot results

% Define the highpass filter frequency
%Fpass = 150/1000; % 150 mHz

% Design the highpass filter
%[b, a] = butter(4, Fpass/(Fs/2), 'high'); % Use butterworth filter order of 4

% Apply the highpass filter to the yaw_from_gyro_HP signal
%yaw_from_gyro_HP_filtered = filter(b, a, yaw_from_gyro_HP);

% Plot the original and filtered signals
%figure;
%subplot(2,1,1);
%plot(IMU_t, yaw_from_gyro_HP, 'b', 'LineWidth', 1.5);
%hold on;
%plot(IMU_t, yaw_from_gyro_HP_filtered, 'r', 'LineWidth', 1.5);
%xlabel('Time (s)');
%ylabel('Orientation (rad)');
%legend({'Original', 'Filtered'}, 'Location', 'northwest');
%title('Highpass Filtering (Fpass = 150 mHz)');
%grid on;

% Calculate and plot the power spectrum of the original and filtered signals
%[pxx, f] = pwelch(yaw_from_gyro_HP, [], [], [], Fs);
%[pxx_filtered, f] = pwelch(yaw_from_gyro_HP_filtered, [], [], [], Fs);
%subplot(2,1,2);
%semilogy(f, 10*log10(pxx), 'b', 'LineWidth', 1.5);
%hold on;
%semilogy(f, 10*log10(pxx_filtered), 'r', 'LineWidth', 1.5);
%xlabel('Frequency (Hz)');
%ylabel('Power Spectrum (dB)');
%legend({'Original', 'Filtered'}, 'Location', 'northwest');
%grid on;

% Show the plots
%sgtitle('Highpass Filtering (Fpass = 150 mHz)');

% Lowpass Filtering
% Fpass = 0.1 Hz
% Fs = 40 Hz
% time = IMU_t
% signal = yaw_from_mag_LP
% plot results

% Define the lowpass filter frequency
%Fpass = 0.1; % 0.1 Hz

% Design the lowpass filter
%[b, a] = butter(4, Fpass/(Fs/2), 'low'); % Use butterworth filter order of 4

% Apply the lowpass filter to the yaw_from_mag_LP signal
%yaw_from_mag_LP_filtered = filter(b, a, yaw_from_mag_LP);

% Plot the original and filtered signals
%figure;
%subplot(2,1,1);
%plot(IMU_t, yaw_from_mag_LP, 'r', 'LineWidth', 1.5);
%hold on;
%plot(IMU_t, yaw_from_mag_LP_filtered, 'b', 'LineWidth', 1.5);
%xlabel('Time (s)');
%ylabel('Orientation (rad)');
%legend({'Original', 'Filtered'}, 'Location', 'northwest');
%title('Lowpass Filtering (Fpass = 0.1 Hz)');
%grid on;

% Calculate and plot the power spectrum of the original and filtered signals
%[pxx, f] = pwelch(yaw_from_mag_LP, [], [], [], Fs);
%[pxx_filtered, f] = pwelch(yaw_from_mag_LP_filtered, [], [], [], Fs);
%subplot(2,1,2);
%semilogy(f, 10*log10(pxx), 'r', 'LineWidth', 1.5);
%hold on;
%semilogy(f, 10*log10(pxx_filtered), 'b', 'LineWidth', 1.5);
%xlabel('Frequency (Hz)');
%ylabel('Power Spectrum (dB)');
%legend({'Original', 'Filtered'}, 'Location', 'northwest');
%grid on;

% Show the plots
%sgtitle('Lowpass Filtering (Fpass = 0.1 Hz)');




% Plot Magnetometer Data Before and After Correction
figure;
hold on;
plot(IMU_t, magX, 'r-', 'LineWidth', 1.5); % Original X-axis magnetometer data
plot(IMU_t, magY, 'b-', 'LineWidth', 1.5); % Original Y-axis magnetometer data
plot(IMU_t, magCor(:,1), 'g--', 'LineWidth', 1.5); % Corrected X-axis magnetometer data
plot(IMU_t, magCor(:,2), 'k--', 'LineWidth', 1.5); % Corrected Y-axis magnetometer data
xlabel('Time (s)');
ylabel('Magnetic Fluctuation (Teslas)');
legend({'MagX (Original)', 'MagY (Original)', 'MagX (Corrected)', 'MagY (Corrected)'}, 'Location', 'east');
title('Magnetometer Data Before and After Correction');
grid on;
hold off;