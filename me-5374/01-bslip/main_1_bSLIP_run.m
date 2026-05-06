%% Task 1 : bSLIP Running Model
clear; clc; close all;
warning('off','sm:sli:setup:compile:SteadyStateStartNotSupported')
%% --- Setup ---
setup_bSLIP_run;                       % Load parameters into base workspace
flag_apex2apex = 0;                    % Task 1 → no apex-to-apex logic
assignin('base','flag_apex2apex',flag_apex2apex);
set_param('bSLIP_run/flag_apex2apex','Value','0');
fprintf('=== Task 1: Running 5-second simulation ===\n');
%% --- Run simulation ---
out = sim('bSLIP_run.slx','StopTime','5');
fprintf('Simulation complete!\n\n');

%% --- Extract data ---
pos       = out.COM_position.Data;
footL_pos = out.footL_position.Data;
footR_pos = out.footR_position.Data;
t         = out.COM_position.Time;
lL        = out.lL.Data;
lR        = out.lR.Data;


%% --- Compute energies ---
m = 80; g = 9.81; k_leg = 20000; l_min = 0.99;
dt = mean(diff(t));
vx = [diff(pos(:,1))/dt; 0];
vy = [diff(pos(:,2))/dt; 0];
KE = 0.5*m*(vx.^2 + vy.^2);
PE = m*g*pos(:,2);
SE_L = 0.5*k_leg*(lL - l_min).^2;
SE_R = 0.5*k_leg*(lR - l_min).^2;
SE_total = SE_L + SE_R;
E_total  = KE + PE + SE_total;

%% --- Figure 1-1 : Spatial Trajectories ---
figure('Position',[100,100,800,600]);
hold on; grid on; box on;
plot(pos(:,1),pos(:,2),'k','LineWidth',2,'DisplayName','COM');
plot(footL_pos(:,1),footL_pos(:,2),'Color',[.6,0,0],'LineWidth',2,'DisplayName','Left foot');
plot(footR_pos(:,1),footR_pos(:,2),'Color',[0,0,.6],'LineWidth',2,'DisplayName','Right foot');
xlabel('x (m)','FontWeight','bold','Color','k');
ylabel('y (m)','FontWeight','bold','Color','k');
title('Figure 1-1 : Spatial Trajectories','FontWeight','bold','Color','k');
legend('Location','best','FontSize',10,'TextColor','k','EdgeColor','k','Color','w');
axis equal;
set(gca,'FontWeight','bold','XColor','k','YColor','k','GridColor','k','Box','on');
set(gcf,'Color','w'); set(gca,'Color','w');

%% --- Figure 1-2 : Energy Trajectories ---
figure('Position',[100,100,800,600]);
hold on; grid on; box on;
plot(t,E_total,'k','LineWidth',2,'DisplayName','Total');
plot(t,KE,'Color',[0,0.45,0.74],'LineWidth',2,'DisplayName','Kinetic');
plot(t,PE,'Color',[0.85,0.33,0.10],'LineWidth',2,'DisplayName','Potential');
plot(t,SE_total,'Color',[0.47,0.67,0.19],'LineWidth',2,'DisplayName','Spring');
xlabel('Time (s)','FontWeight','bold','Color','k');
ylabel('Energy (J)','FontWeight','bold','Color','k');
title('Figure 1-2 : Energy Trajectories','FontWeight','bold','Color','k');
legend('Location','best','FontSize',10,'TextColor','k','EdgeColor','k','Color','w');
set(gca,'FontWeight','bold','XColor','k','YColor','k','GridColor','k','Box','on');
set(gcf,'Color','w'); set(gca,'Color','w');

fprintf('=== Task 1 Complete ===\n');

