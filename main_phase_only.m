% main_phase_only.m
% Phase-only PSO implementation (Direction B) – new file, does not modify
% existing project files. Structure mirrors `main.m` where relevant.
%
% Usage: run `main_phase_only` from MATLAB to execute the PSO phase-only
% optimization. The script creates `W_ref` (like `main.m`) containing the
% optimized beamforming vector and plots results.
close all; clear; clc;
%% Variable initialization
theta = (-90:0.1:90-0.1)*pi/180; % rad
lambda = 1; % Wavelength
M = 12; % number of elements (change as needed)
A = generateSteeringVector(theta, M, lambda);

% Desired communication direction(s)
desDirs_c = 0.0;

%% Equivalent directions and array response
Q = 160; % grid resolution
phi = 1;
eqDir = -1:phi/Q:1-phi/Q;
Aq = generateQuantizedArrResponse(M, eqDir);

%% Desired pattern and initial BF
[PdM, P_refGen, W0] = generateDesPattern(eqDir, sin(desDirs_c), Aq);
P_init = ones(size(eqDir));
PM = P_init;
alpha = sort([find(ismember(eqDir, eqDir(1:4:end))), find(PdM)]);

%% PSO phase-only optimization
% Options for PSO
opts.swarmSize = 60;
opts.maxIter = 80;
opts.w = 0.7; % inertia
opts.c1 = 1.5; opts.c2 = 1.5; % cognitive and social
opts.quantLevels = 0; % 0 = no quantization, >1 to quantize to L levels
opts.verbose = true;

% Run PSO: returns optimal phase vector and beamforming vector
[theta_opt, w_opt, cost_hist] = opt_pso_phase_only(M, Aq, PdM, alpha, opts);

%% Save optimized reference beam as in `main.m` style
W_ref = zeros(M, 1);
W_ref(:, 1) = w_opt;

%% Plotting - compare desired and optimized patterns
figure; hold on;
plot(eqDir, 10*log10(PdM/max(PdM)), 'm-*');
plot(eqDir, 10*log10(abs(W_ref'*Aq)/max(abs(W_ref'*Aq))), 'r');
legend('Desired', 'PSO Phase-only Optimized');
xlabel('Equivalent directions'); ylabel('|A|, dB');
xlim([-1 1]); ylim([-35, 1]); grid on;

%% Show phase result and cost history
figure; subplot(2,1,1);
plot(unwrap(theta_opt)); title('Optimized phases (rad)'); xlabel('Element'); ylabel('Phase');
subplot(2,1,2); plot(cost_hist); title('PSO cost history'); xlabel('Iteration'); ylabel('Cost');

%% Example: displace and combine (optional mirror of `main.m`)
spacing = 0.2; deltas = -0.8:spacing:0.8;
W_dd = zeros(M, length(deltas));
for i = 1:length(deltas)
    W_dd(:, i) = displacePattern(W_ref, deltas(i), M);
end

% Normalize and combine
W_dd = W_dd ./ vecnorm(W_dd, 2, 2);
ro = 0.5;
comBeamIdx = cast(length(deltas)/2, 'uint32');
W_t = zeros(M, length(deltas)-1);
j=1;
for i = 1:size(W_dd, 2)
    if i~=comBeamIdx
        W_t(:, j) = sqrt(ro)*W_dd(:, comBeamIdx) + sqrt(1-ro)*W_dd(:, i);
        j = j + 1;
    end
end

% Plot combined beam (single example)
figure; hold on; plot(eqDir, 10*log10(abs(W_t(:,1)'*Aq)/max(abs(W_t(:,1)'*Aq)))); xlabel('Equivalent directions'); ylabel('|A|, dB'); xlim([-1 1]); grid on;

%% Plot the combined beams in angle domain (like figure 3 in `main.m`)
figure; hold on;
for i = 1:size(W_t, 2)
    plot(theta, 10*log10(abs(W_t(:, i)'*A)/max(abs(W_t(:, i)'*A))));
end
xlabel('\theta, rad');
ylabel('|A(\theta)|, dB');
grid on;
xlim([-pi/2, pi/2]);
ylim([-15, 0]);

%% Comparison with Two-Step ILS results
% Load or compute Two-Step ILS results
W_ref_ILS = zeros(M, 1);
W_ref_ILS(:, 1) = twoStepILS(50, alpha, Aq, W0, PM, PdM);

% Plot comparison of desired, PSO, and Two-Step ILS patterns
figure; hold on;
plot(eqDir, 10*log10(PdM/max(PdM)), 'm-*');
plot(eqDir, 10*log10(abs(W_ref'*Aq)/max(abs(W_ref'*Aq))), 'r');
plot(eqDir, 10*log10(abs(W_ref_ILS'*Aq)/max(abs(W_ref_ILS'*Aq))), 'b--');
legend('Desired', 'PSO Optimized', 'Two-Step ILS Optimized');
xlabel('Equivalent directions'); ylabel('|A|, dB');
xlim([-1 1]); ylim([-35, 1]); grid on;

title('Comparison of Beam Patterns: PSO vs Two-Step ILS');

%% Comparison of Figure 4 (PSO) with Figure 3 (Two-Step ILS) from main.m
% Plot combined beams in angle domain for PSO (Figure 4)
figure; hold on;
% Plot PSO combined beams in red (consistent color)
psocol = [0.85, 0.1, 0.1];
ilscoll = [0, 0.45, 0.74];
for i = 1:size(W_t, 2)
    plot(theta, 10*log10(abs(W_t(:, i)'*A)/max(abs(W_t(:, i)'*A))), 'Color', psocol, 'LineWidth', 0.8);
end

% Load or compute combined beams for Two-Step ILS (Figure 3 from main.m)
W_dd_ILS = zeros(M, length(deltas));
for i = 1:length(deltas)
    W_dd_ILS(:, i) = displacePattern(W_ref_ILS, deltas(i), M);
end
W_dd_ILS = W_dd_ILS ./ vecnorm(W_dd_ILS, 2, 2);
W_t_ILS = zeros(M, length(deltas)-1);
j = 1;
for i = 1:size(W_dd_ILS, 2)
    if i ~= comBeamIdx
        W_t_ILS(:, j) = sqrt(ro)*W_dd_ILS(:, comBeamIdx) + sqrt(1-ro)*W_dd_ILS(:, i);
        j = j + 1;
    end
end

% Plot combined beams for Two-Step ILS (blue dashed)
for i = 1:size(W_t_ILS, 2)
    plot(theta, 10*log10(abs(W_t_ILS(:, i)'*A)/max(abs(W_t_ILS(:, i)'*A))), 'Color', ilscoll, 'LineStyle', '--', 'LineWidth', 0.8);
end

% Create explicit legend handles so colors are shown correctly
h1 = plot(nan, nan, 'Color', psocol, 'LineWidth', 1);
h2 = plot(nan, nan, 'Color', ilscoll, 'LineStyle', '--', 'LineWidth', 1);
xlabel('\theta, rad');
ylabel('|A(\theta)|, dB');
grid on;
xlim([-pi/2, pi/2]);
ylim([-15, 0]);
legend([h1, h2], 'PSO Combined Beams', 'Two-Step ILS Combined Beams');
title('Comparison of Combined Beams: PSO vs Two-Step ILS');

% End of script
