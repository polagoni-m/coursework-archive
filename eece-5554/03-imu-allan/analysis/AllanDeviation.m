% EECE 5554 Lab 3 IMU, 5 Hour Test
% Reading IMU data from CSV file
dataRoot = fullfile(fileparts(mfilename('fullpath')), '..', 'data'); % folder with the input CSV (edit to point at your data)

% Specify the path to the CSV file
csvPath = fullfile(dataRoot, 'imu.csv'); % Update with the actual path to your CSV file

% Check if the CSV file exists
if exist(csvPath, 'file') ~= 2
    error('File does not exist at the specified path: %s', csvPath);
end

% Read the CSV file
data = readtable(csvPath);

% Extract data from the appropriate columns
gyroX = data.imu_angular_velocity_x; % Column name for X-axis angular velocity
gyroY = data.imu_angular_velocity_y; % Column name for Y-axis angular velocity
gyroZ = data.imu_angular_velocity_z; % Column name for Z-axis angular velocity
accX = data.imu_linear_acceleration_x; % Column name for X-axis linear acceleration
accY = data.imu_linear_acceleration_y; % Column name for Y-axis linear acceleration
accZ = data.imu_linear_acceleration_z; % Column name for Z-axis linear acceleration

% Optional: Remove last 1000 seconds of data if necessary
removeSamples = 1000 * 40; % Adjust this if your data collection rate changes
if length(gyroX) > removeSamples
    gyroX = gyroX(1:end-removeSamples);
    gyroY = gyroY(1:end-removeSamples);
    gyroZ = gyroZ(1:end-removeSamples);
    accX = accX(1:end-removeSamples);
    accY = accY(1:end-removeSamples);
    accZ = accZ(1:end-removeSamples);
end

% Fix Time
IMUtimeS = data.imu_header_stamp_secs; % Column for seconds
IMUtimeNS = data.imu_header_stamp_nsecs; % Column for nanoseconds
IMUtimeNS = IMUtimeNS / 1e9; % Convert nanoseconds to seconds
IMU_t = double(IMUtimeS) + IMUtimeNS; % Combine seconds and nanoseconds
IMU_t = IMU_t - IMU_t(1); % Start from zero

% Allan Variance Calculation
t0 = 1 / 40; % for 40 Hz sampling rate
type = ["GyroX"; "GyroY"; "GyroZ"; "AccX"; "AccY"; "AccZ"];
list = [gyroX, gyroY, gyroZ, accX, accY, accZ];

for x = 1:6
    omega = list(:, x);
    theta = cumsum(omega, 1) * t0;

    % Allan Variance Calculation
    maxNumM = 100;
    L = size(theta, 1);
    maxM = 2.^floor(log2(L / 2));
    m = logspace(log10(1), log10(maxM), maxNumM).';
    m = ceil(m); % m must be an integer.
    m = unique(m); % Remove duplicates.

    tau = m * t0;

    avar = zeros(numel(m), 1);
    for i = 1:numel(m)
        mi = m(i);
        avar(i, :) = sum( ...
            (theta(1 + 2 * mi:L) - 2 * theta(1 + mi:L - mi) + theta(1:L - 2 * mi)).^2, 1);
    end
    avar = avar ./ (2 * tau.^2 .* (L - 2 * m));
    adev = sqrt(avar);
    
    % Angle Random Walk
    slope = -0.5;
    logtau = log10(tau);
    logadev = log10(adev);
    dlogadev = diff(logadev) ./ diff(logtau);
    [~, i] = min(abs(dlogadev - slope));
    
    b = logadev(i) - slope * logtau(i);
    logN = slope * log(1) + b;
    N = 10^logN;
    disp(type(x) + " N: " + N)

    tauN = 1;
    lineN = N ./ sqrt(tau);
    
    % Rate Random Walk
    slope = 0.5;
    logtau = log10(tau);
    logadev = log10(adev);
    dlogadev = diff(logadev) ./ diff(logtau);
    [~, i] = min(abs(dlogadev - slope));

    b = logadev(i) - slope * logtau(i);
    logK = slope * log10(3) + b;
    K = 10^logK;
    disp(type(x) + " K: " + K);
    
    tauK = 3;
    lineK = K .* sqrt(tau / 3);
    
    % Bias Instability
    slope = 0;
    logtau = log10(tau);
    logadev = log10(adev);
    dlogadev = diff(logadev) ./ diff(logtau);
    [~, i] = min(abs(dlogadev - slope));

    b = logadev(i) - slope * logtau(i);
    scfB = sqrt(2 * log(2) / pi);
    logB = b - log10(scfB);
    B = 10^logB;
    disp(type(x) + " B: " + B)

    tauB = tau(i);
    lineB = B * scfB * ones(size(tau));
    
    % Plot Allan Deviation with all Lines
    tauParams = [tauN, tauK, tauB];
    params = [N, K, scfB * B];
    figure
    loglog(tau, adev, tau, [lineN, lineK, lineB], '--', ...
        tauParams, params, 'o')
    title("Allan Deviation with Noise Parameters for " + type(x))
    xlabel('\tau')
    ylabel('\sigma(\tau)')
    
    if x >= 1 && x <= 3
        legend('$\sigma (rad/s)$', '$\sigma_N ((rad/s)/\sqrt{Hz})$', ...
            '$\sigma_K ((rad/s)\sqrt{Hz})$', '$\sigma_B (rad/s)$', 'Interpreter', 'latex')
    elseif x >= 4 && x <= 6
        legend('$\sigma (m/s^2)$', '$\sigma_N ((m/s^2)/\sqrt{Hz})$', ...
            '$\sigma_K ((m/s^2)\sqrt{Hz})$', '$\sigma_B (m/s^2)$', 'Interpreter', 'latex')
    end
    text(tauParams, params, {'N', 'K', '0.664B'})
    grid on
    axis equal
end
