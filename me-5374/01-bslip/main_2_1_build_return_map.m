%% Task 2.1: Build Apex-to-Apex Return Map

clear; clc; close all;
warning('off','sm:sli:setup:compile:SteadyStateStartNotSupported')
%% Model parameters
m = 80;              % Body mass (kg)
g = 9.81;            % Gravity (m/s^2)
y_ref = 1;           % Reference apex height (m)
xdot_ref = 5;        % Reference horizontal speed (m/s)
E_sys = m*g*y_ref + 0.5*m*xdot_ref^2;  % Total system energy (J)

fprintf('=== Apex-to-Apex Return Map Builder ===\n');
fprintf('Reference System Energy: %.2f J\n\n', E_sys);

%% Sweep ranges
y0_vec = 0.97:0.02:1.99;              % Initial apex heights (m)
phi_td_deg = [15, 20, 25];            % Touchdown angles (degrees)
phi_td_rad = deg2rad(phi_td_deg);

%% Preallocate results
y_i_mat = y0_vec';
y_ip1_mat = zeros(length(y0_vec), length(phi_td_rad));

%% Set fixed parameters for all runs
platform_height = 0;                   % Ground level (m)
flag_apex2apex = 1;                    % Enable apex-to-apex termination
assignin('base', 'platform_height', platform_height);
assignin('base', 'flag_apex2apex', flag_apex2apex);

%% Clear persistent variables in controller
clear bSLIP_Controller

%% Run sweeps
fprintf('=== Starting Return Map Generation ===\n');

for k = 1:length(phi_td_rad)
    phi_td = phi_td_rad(k);
    fprintf('\n--- Running sweep for phi_td = %d deg ---\n', phi_td_deg(k));
    
    for j = 1:length(y0_vec)
        % Initial apex height
        y0 = y0_vec(j);
        
        % Compute required xdot0 for energy matching
        xdot0 = sqrt(2/m * (E_sys - m*g*y0));
        
        % Fixed initial conditions
        x0 = 0;                    
        ydot0 = 0;                 % Zero vertical velocity at apex
        
        % Hip angles and leg lengths
        phi_L0 = deg2rad(20);
        phi_R0 = deg2rad(-20);
        lL0 = 0.99;
        lR0 = 0.99;
        dphi_L0 = 0;
        dphi_R0 = 0;
        dlL0 = 0;
        dlR0 = 0;
        
        % Assign all variables to base workspace
        assignin('base', 'x0', x0);
        assignin('base', 'y0', y0);
        assignin('base', 'xdot0', xdot0);
        assignin('base', 'ydot0', ydot0);
        assignin('base', 'phi_L0', phi_L0);
        assignin('base', 'phi_R0', phi_R0);
        assignin('base', 'lL0', lL0);
        assignin('base', 'lR0', lR0);
        assignin('base', 'dphi_L0', dphi_L0);
        assignin('base', 'dphi_R0', dphi_R0);
        assignin('base', 'dlL0', dlL0);
        assignin('base', 'dlR0', dlR0);
        assignin('base', 'phi_td', phi_td);
        
        % Print progress
        fprintf('  Sim %d/%d: y0 = %.2f m, phi_td = %d deg ... ', ...
                j, length(y0_vec), y0, phi_td_deg(k));
        
        try
            % Run simulation
            simOut = sim('bSLIP_run.slx', ...
                        'StopTime', '6', ...
                        'SimulationMode', 'normal', ...
                        'SaveOutput', 'on', ...
                        'SaveTime', 'on');
            
            % Extract COM position data
            y_data = simOut.COM_position.Data(:,2);      % COM Y position
            t_data = simOut.COM_position.Time;
            
            % Compute vertical velocity numerically
            dt = mean(diff(t_data));
            ydot_data = gradient(y_data, dt);
            
            % Find first apex (starting condition)
            idx_apex = find(ydot_data(1:end-1) > 0 & ydot_data(2:end) <= 0, 1);
            
            if isempty(idx_apex)
                y_ip1_mat(j,k) = NaN;
                fprintf('no apex found\n');
                continue;
            end
            
            % Find next apex (return map destination)
            idx_apex_next = NaN;
            for n = idx_apex+1:length(ydot_data)-1
                if ydot_data(n) > 0 && ydot_data(n+1) <= 0
                    idx_apex_next = n;
                    break;
                end
            end
            
            if isnan(idx_apex_next)
                y_ip1_mat(j,k) = NaN;
                fprintf('no next apex\n');
            else
                y_ip1_mat(j,k) = y_data(idx_apex_next);
                fprintf('y_next = %.3f m\n', y_data(idx_apex_next));
            end
            
        catch ME
            fprintf('ERROR: %s\n', ME.message);
            y_ip1_mat(j,k) = NaN;
        end
    end
end

%% Save results
save('bSLIP_return_map.mat', 'y_i_mat', 'y_ip1_mat', 'phi_td_deg', 'E_sys');
fprintf('\n=== Return map data saved to bSLIP_return_map.mat ===\n');
