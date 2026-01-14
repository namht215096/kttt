% main_pso_inertia.m
% Run PSO with decreasing inertia weight and plot results (structure like main_phase_only)
close all; clear; clc;
%% Variable initialization
theta = (-90:0.1:90-0.1)*pi/180; lambda = 1; M = 12;
A = generateSteeringVector(theta, M, lambda);
desDirs_c = 0.0;
Q = 160; phi = 1; eqDir = -1:phi/Q:1-phi/Q; Aq = generateQuantizedArrResponse(M, eqDir);
[PdM, P_refGen, W0] = generateDesPattern(eqDir, sin(desDirs_c), Aq);
P_init = ones(size(eqDir)); PM = P_init;
alpha = sort([find(ismember(eqDir, eqDir(1:4:end))), find(PdM)]);

%% PSO inertia options
opts.swarmSize = 60; opts.maxIter = 80; opts.wMax = 0.9; opts.wMin = 0.4; opts.c1 = 1.5; opts.c2 = 1.5; opts.quantLevels = 0; opts.verbose = true;
[theta_opt, w_opt, cost_hist] = opt_pso_inertia(M, Aq, PdM, alpha, opts);

W_ref = zeros(M,1); W_ref(:,1) = w_opt;

% Plot desired vs optimized
figure; hold on; plot(eqDir, 10*log10(PdM/max(PdM)), 'm-*'); plot(eqDir, 10*log10(abs(W_ref'*Aq)/max(abs(W_ref'*Aq))), 'r');
legend('Desired', 'PSO Inertia Optimized'); xlabel('Equivalent directions'); ylabel('|A|, dB'); xlim([-1 1]); ylim([-35,1]); grid on;

% Show phases and cost history
figure; subplot(2,1,1); plot(unwrap(theta_opt)); title('Optimized phases (rad) - Inertia PSO'); xlabel('Element'); ylabel('Phase');
subplot(2,1,2); plot(cost_hist); title('PSO Inertia cost history'); xlabel('Iteration'); ylabel('Cost');

% Displace and combine (same as main_phase_only)
spacing = 0.2; deltas = -0.8:spacing:0.8; W_dd = zeros(M, length(deltas));
for i=1:length(deltas), W_dd(:,i)=displacePattern(W_ref, deltas(i), M); end
W_dd = W_dd ./ vecnorm(W_dd,2,2); ro=0.5; comBeamIdx = cast(length(deltas)/2,'uint32'); W_t=zeros(M,length(deltas)-1); j=1;
for i=1:size(W_dd,2), if i~=comBeamIdx, W_t(:,j)=sqrt(ro)*W_dd(:,comBeamIdx)+sqrt(1-ro)*W_dd(:,i); j=j+1; end; end

figure; hold on; for i=1:size(W_t,2), plot(theta, 10*log10(abs(W_t(:,i)'*A)/max(abs(W_t(:,i)'*A)))); end
xlabel('\theta, rad'); ylabel('|A(\theta)|, dB'); grid on; xlim([-pi/2,pi/2]); ylim([-15,0]);

% Compare with ILS
W_ref_ILS = zeros(M,1); W_ref_ILS(:,1) = twoStepILS(50, alpha, Aq, W0, PM, PdM);
% Figure 5: plot Desired, PSO Inertia, Two-Step ILS with explicit colors and handles
figure; hold on;
col_des = [0.75, 0, 0.75]; % magenta-like
col_pso = [0.85, 0.1, 0.1]; % red
col_ils = [0, 0.45, 0.74];   % blue
h_des = plot(eqDir, 10*log10(PdM/max(PdM)), 'Color', col_des, 'LineStyle', '-', 'Marker', '*');
h_pso = plot(eqDir, 10*log10(abs(W_ref'*Aq)/max(abs(W_ref'*Aq))), 'Color', col_pso, 'LineWidth', 1);
h_ils = plot(eqDir, 10*log10(abs(W_ref_ILS'*Aq)/max(abs(W_ref_ILS'*Aq))), 'Color', col_ils, 'LineStyle', '--', 'LineWidth', 1);
legend([h_des, h_pso, h_ils], 'Desired', 'PSO Inertia', 'Two-Step ILS'); xlabel('Equivalent directions'); ylabel('|A|, dB'); xlim([-1 1]); ylim([-35 1]); grid on;

% Combined beams comparison (PSO Inertia vs ILS)
figure; hold on;
% plot PSO combined beams in red and ILS combined beams in blue dashed
psocol = [0.85, 0.1, 0.1];
ilscoll = [0, 0.45, 0.74];
for i=1:size(W_t,2)
	plot(theta, 10*log10(abs(W_t(:,i)'*A)/max(abs(W_t(:,i)'*A))), 'Color', psocol, 'LineWidth', 0.8);
end
W_dd_ILS = zeros(M, length(deltas)); for i=1:length(deltas), W_dd_ILS(:,i)=displacePattern(W_ref_ILS,deltas(i),M); end
W_dd_ILS = W_dd_ILS ./ vecnorm(W_dd_ILS,2,2); W_t_ILS=zeros(M,length(deltas)-1); j=1; for i=1:size(W_dd_ILS,2), if i~=comBeamIdx, W_t_ILS(:,j)=sqrt(ro)*W_dd_ILS(:,comBeamIdx)+sqrt(1-ro)*W_dd_ILS(:,i); j=j+1; end; end
for i=1:size(W_t_ILS,2)
	plot(theta, 10*log10(abs(W_t_ILS(:,i)'*A)/max(abs(W_t_ILS(:,i)'*A))), 'Color', ilscoll, 'LineStyle', '--', 'LineWidth', 0.8);
end
% explicit legend handles so colors/styles match
h1 = plot(nan, nan, 'Color', psocol, 'LineWidth', 1);
h2 = plot(nan, nan, 'Color', ilscoll, 'LineStyle', '--', 'LineWidth', 1);
xlabel('\theta, rad'); ylabel('|A(\theta)|, dB'); grid on; xlim([-pi/2,pi/2]); ylim([-15,0]);
legend([h1, h2], 'PSO Inertia Combined','Two-Step ILS Combined');

% End
