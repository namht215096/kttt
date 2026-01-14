% time_compare.m
% Script to measure and compare runtime of Two-Step ILS and PSO phase-only
% Save this file in the project folder and run in MATLAB to get timing.
close all; clear; clc;

% Parameters (match those from main_phase_only)
M = 12;
Q = 160; phi = 1;
eqDir = -1:phi/Q:1-phi/Q;
Aq = generateQuantizedArrResponse(M, eqDir);
[PdM, P_refGen, W0] = generateDesPattern(eqDir, sin(0.0), Aq);
P_init = ones(size(eqDir)); PM = P_init;
alpha = sort([find(ismember(eqDir, eqDir(1:4:end))), find(PdM)]);

% ==== User-configurable timing/test parameters ==== 
% Number of repeated runs to average timing
nRuns = 3;
% PSO parameters (change these to test different settings)
pso_swarm = 60;      % swarm size
pso_maxIter = 80;    % number of PSO iterations
% Two-Step ILS iterations
ils_iters = 50;

% Prepare containers for results
ils_times = zeros(nRuns,1);
ils_results = cell(nRuns,1);
for r=1:nRuns
    tstart = tic;
    W_ref_ils = twoStepILS(ils_iters, alpha, Aq, W0, PM, PdM);
    ils_times(r) = toc(tstart);
    ils_results{r} = W_ref_ils;
    fprintf('ILS run %d (iters=%d): %.4f s\n', r, ils_iters, ils_times(r));
end
ils_mean = mean(ils_times);

% PSO timing: run opt_pso_phase_only and measure elapsed time
pso_opts = struct(); pso_opts.swarmSize = pso_swarm; pso_opts.maxIter = pso_maxIter; pso_opts.w = 0.7; pso_opts.c1 = 1.5; pso_opts.c2 = 1.5; pso_opts.quantLevels = 0; pso_opts.verbose = false;
pso_times = zeros(nRuns,1);
pso_costs = cell(nRuns,1);
pso_thetas = cell(nRuns,1);
pso_descr = sprintf('PSO run (swarm=%d, iter=%d)', pso_swarm, pso_maxIter);
for r=1:nRuns
    tstart = tic;
    [theta_opt, w_opt, cost_hist] = opt_pso_phase_only(M, Aq, PdM, alpha, pso_opts);
    pso_times(r) = toc(tstart);
    pso_costs{r} = cost_hist;
    pso_thetas{r} = theta_opt;
    fprintf('PSO run %d (%s): %.4f s\n', r, pso_descr, pso_times(r));
end
pso_mean = mean(pso_times);

fprintf('\nSummary (average of %d runs):\n', nRuns);
fprintf('  Two-Step ILS average time: %.4f s\n', ils_mean);
fprintf('  PSO (swarm=%d, iter=%d) average time: %.4f s\n', pso_swarm, pso_maxIter, pso_mean);

% Compute quality metric on alpha (RMSE between normalized patterns)
Pd_norm = PdM / max(PdM);
ils_rmse = zeros(nRuns,1);
pso_rmse = zeros(nRuns,1);
for r=1:nRuns
    W = ils_results{r}; patt = abs(W' * Aq); patt = patt / max(patt);
    err = patt(alpha) - Pd_norm(alpha);
    ils_rmse(r) = sqrt(mean(err.^2));
    theta = pso_thetas{r}; w = (1/sqrt(M))*exp(1j*theta);
    patt2 = abs(w' * Aq); patt2 = patt2 / max(patt2);
    err2 = patt2(alpha) - Pd_norm(alpha);
    pso_rmse(r) = sqrt(mean(err2.^2));
end
fprintf('\nQuality (RMSE on alpha, lower is better):\n');
fprintf('  ILS RMSE mean: %.4e (std %.4e)\n', mean(ils_rmse), std(ils_rmse));
fprintf('  PSO RMSE mean: %.4e (std %.4e)\n', mean(pso_rmse), std(pso_rmse));

% Plot one example comparison of patterns
figure; hold on;
plot(eqDir, 10*log10(PdM/max(PdM)), 'm-*');
Wex = ils_results{1}; plot(eqDir, 10*log10(abs(Wex'*Aq)/max(abs(Wex'*Aq))), 'b--');
theta_ex = pso_thetas{1}; Wp = (1/sqrt(M))*exp(1j*theta_ex); plot(eqDir, 10*log10(abs(Wp'*Aq)/max(abs(Wp'*Aq))), 'r');
legend('Desired','ILS','PSO'); xlabel('Equivalent directions'); ylabel('|A|, dB'); xlim([-1 1]); ylim([-35 1]); grid on;

% Save results to MAT file
save('time_compare_results.mat', 'ils_times', 'pso_times', 'ils_rmse', 'pso_rmse', 'ils_results', 'pso_thetas');

fprintf('\nResults saved to time_compare_results.mat\n');
