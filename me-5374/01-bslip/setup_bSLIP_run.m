%% Setup Script for bSLIP Running Model
clear;

% Physical constants
g = 9.81;
m = 80;

% Leg parameters
k_leg = 20000;
c_leg = 250;
l_min = 0.990;
l_swing = 0.90;

% Controller parameters
kp_hip = 1800;
kd_hip = 80;
phi_td = 0.349;      % 20 degrees
F_sw = 7000;

% Initial conditions
x0 = 0;
y0 = 1.0;
xdot0 = 5.0;
ydot0 = 0.0;

% Hip initial angles
phi_R0 = -0.349;      % RIGHT = +20 deg
phi_L0 = 0.349;     % LEFT = -20 deg

% Leg initial lengths
lL0 = 0.99;
lR0 = 0.99;

% Initial velocities
dphi_L0 = 0;
dphi_R0 = 0;
dlL0 = 0;
dlR0 = 0;

% Ground/contact
platform_height = 0;
stiffness = 1e6;
damping = 1e6;
mu_static = 1;
mu_dynamic = 1;

% Termination
double_support_threshold = 1.0;
collapse_threshold = 0.5;
penetration_threshold = 0.05;

% Assign to base workspace
assignin('base','g',g);
assignin('base','m',m);
assignin('base','k_leg',k_leg);
assignin('base','c_leg',c_leg);
assignin('base','l_min',l_min);
assignin('base','l_swing',l_swing);
assignin('base','kp_hip',kp_hip);
assignin('base','kd_hip',kd_hip);
assignin('base','phi_td',phi_td);
assignin('base','F_sw',F_sw);
assignin('base','x0',x0);
assignin('base','y0',y0);
assignin('base','xdot0',xdot0);
assignin('base','ydot0',ydot0);
assignin('base','phi_L0',phi_L0);
assignin('base','phi_R0',phi_R0);
assignin('base','lL0',lL0);
assignin('base','lR0',lR0);
assignin('base','dphi_L0',dphi_L0);
assignin('base','dphi_R0',dphi_R0);
assignin('base','dlL0',dlL0);
assignin('base','dlR0',dlR0);
assignin('base','platform_height',platform_height);
assignin('base','stiffness',stiffness);
assignin('base','damping',damping);
assignin('base','mu_static',mu_static);
assignin('base','mu_dynamic',mu_dynamic);
assignin('base','double_support_threshold',double_support_threshold);
assignin('base','collapse_threshold',collapse_threshold);
assignin('base','penetration_threshold',penetration_threshold);

fprintf('Setup complete!\n');
