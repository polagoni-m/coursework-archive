%% Task 2.2: Plot Apex-to-Apex Return Map

clear; clc; close all;

%% Load data
load('bSLIP_return_map.mat');

fprintf('=== Plotting Return Map ===\n');
fprintf('Loaded data for touchdown angles: %s degrees\n', mat2str(phi_td_deg));

%% Create Figure 2-1: Apex-Height Return Map
figure('Position', [100, 100, 800, 600]);
hold on;
grid on;
box on;

% Plot slope-1 line (fixed points)
plot(y_i_mat, y_i_mat, 'Color', [.5, .5, .5], 'LineWidth', 1, ...
     'DisplayName', 'Slope 1 (Fixed Points)');

% Plot return map for phi_td = 15 degrees
plot(y_i_mat, y_ip1_mat(:,1), 'LineStyle', '--', 'Color', [0, 0, 0], ...
     'LineWidth', 1, 'DisplayName', sprintf('\\phi_{td} = %d°', phi_td_deg(1)));

% Plot return map for phi_td = 20 degrees
plot(y_i_mat, y_ip1_mat(:,2), 'LineStyle', ':', 'Color', [0, 0, 0], ...
     'LineWidth', 1, 'DisplayName', sprintf('\\phi_{td} = %d°', phi_td_deg(2)));

% Plot return map for phi_td = 25 degrees
plot(y_i_mat, y_ip1_mat(:,3), 'LineStyle', '-.', 'Color', [0, 0, 0], ...
     'LineWidth', 1, 'DisplayName', sprintf('\\phi_{td} = %d°', phi_td_deg(3)));

%% Labels and legend
xlabel('Apex Height y_i (m)', 'FontSize', 12);
ylabel('Apex Height y_{i+1} (m)', 'FontSize', 12);
title('Apex-to-Apex Return Map for bSLIP Running', 'FontSize', 14);
legend('Location', 'best', 'FontSize', 10);
set(gca, 'FontSize', 11);

set(gcf, 'Color', 'w');    % Figure background white
set(gca, 'Color', 'w');    % Axes background white

set(gca, 'XColor', 'k', 'YColor', 'k', 'Box', 'on');      % Black axes and box border
set(gca, 'GridColor', 'k', 'MinorGridColor', 'k');        % Black gridlines
set(gca, 'LineWidth', 1.2);                               % Thicker axes border

set(gca, 'FontWeight', 'bold');                           % Bold axis/tick labels

title('Apex-to-Apex Return Map for bSLIP Running', 'FontWeight', 'bold', 'Color', 'k');
xlabel('Apex Height y_i (m)', 'FontWeight', 'bold', 'Color', 'k');
ylabel('Apex Height y_{i+1} (m)', 'FontWeight', 'bold', 'Color', 'k');

grid on;

legend('Location', 'best', 'FontSize', 10, 'TextColor', 'k', 'EdgeColor', 'k', 'Color', 'w');



fprintf('Figure 2-1 plotted successfully.\n');
