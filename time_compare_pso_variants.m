% time_compare_pso_variants.m
% Compare runtime and quality for:
%  - orig PSO (opt_pso_phase_only)
%  - PSO with Clerc constriction (opt_pso_clerc)
%  - PSO with decreasing inertia (opt_pso_inertia)
%  - Two‑Step ILS (twoStepILS)
%
% Usage: run in MATLAB from project folder. Adjust options in the 'Config' block.

close all; clear; clc;

% ===== Config (edit these) =====
M = 12;                % number of array elements
Q = 160; phi = 1;
eqDir = -1:phi/Q:1-phi/Q;
Aq = generateQuantizedArrResponse(M, eqDir);
[PdM, P_refGen, W0] = generateDesPattern(eqDir, sin(0.0), Aq);
P_init = ones(size(eqDir)); PM = P_init;
alpha = sort([find(ismember(eqDir, eqDir(1:4:end))), find(PdM)]);

nRuns = 3;             % average over nRuns runs

% PSO parameters (shared baseline)
pso_swarm = 60;
pso_maxIter = 80;

% Specific PSO variant options (will override where needed)
opts_orig = struct('swarmSize', pso_swarm, 'maxIter', pso_maxIter, 'w', 0.7, 'c1', 1.5, 'c2', 1.5, 'quantLevels', 0, 'verbose', false);
opts_clerc = struct('swarmSize', pso_swarm, 'maxIter', pso_maxIter, 'c1', 2.05, 'c2', 2.05, 'quantLevels', 0, 'verbose', false);
opts_inertia = struct('swarmSize', pso_swarm, 'maxIter', pso_maxIter, 'wMax', 0.9, 'wMin', 0.4, 'c1', 1.5, 'c2', 1.5, 'quantLevels', 0, 'verbose', false);

% ILS iterations
ils_iters = 50;

% Methods list
methods = {'orig','clerc','inertia','ils'};

% Containers for results
times = struct(); rmse = struct(); bests = struct(); costs = struct();
for m = 1:length(methods)
    times.(methods{m}) = zeros(nRuns,1);
    rmse.(methods{m}) = zeros(nRuns,1);
    bests.(methods{m}) = cell(nRuns,1);
    costs.(methods{m}) = cell(nRuns,1);
end

% Precompute normalized desired on alpha
Pd_norm = PdM / max(PdM); Pd_norm = Pd_norm(:);

% Run experiments
for r = 1:nRuns
    fprintf('--- Run %d/%d ---\n', r, nRuns);
    % 1) Original PSO
    t0 = tic;
    [theta_o, w_o, cost_o] = opt_pso_phase_only(M, Aq, PdM, alpha, opts_orig);
    times.orig(r) = toc(t0);
    bests.orig{r} = w_o; costs.orig{r} = cost_o;
    patt = abs(w_o' * Aq); patt = patt(:); patt = patt / max(patt);
    err = patt(alpha) - Pd_norm(alpha); rmse.orig(r) = sqrt(mean(err.^2));
    fprintf('orig PSO: %.4f s, RMSE=%.4e\n', times.orig(r), rmse.orig(r));

    % 2) Clerc PSO
    t0 = tic;
    [theta_c, w_c, cost_c] = opt_pso_clerc(M, Aq, PdM, alpha, opts_clerc);
    times.clerc(r) = toc(t0);
    bests.clerc{r} = w_c; costs.clerc{r} = cost_c;
    patt = abs(w_c' * Aq); patt = patt(:); patt = patt / max(patt);
    err = patt(alpha) - Pd_norm(alpha); rmse.clerc(r) = sqrt(mean(err.^2));
    fprintf('clerc PSO: %.4f s, RMSE=%.4e\n', times.clerc(r), rmse.clerc(r));

    % 3) Inertia PSO
    t0 = tic;
    [theta_i, w_i, cost_i] = opt_pso_inertia(M, Aq, PdM, alpha, opts_inertia);
    times.inertia(r) = toc(t0);
    bests.inertia{r} = w_i; costs.inertia{r} = cost_i;
    patt = abs(w_i' * Aq); patt = patt(:); patt = patt / max(patt);
    err = patt(alpha) - Pd_norm(alpha); rmse.inertia(r) = sqrt(mean(err.^2));
    fprintf('inertia PSO: %.4f s, RMSE=%.4e\n', times.inertia(r), rmse.inertia(r));

    % 4) Two-Step ILS
    t0 = tic;
    W_ils = twoStepILS(ils_iters, alpha, Aq, W0, PM, PdM);
    times.ils(r) = toc(t0);
    bests.ils{r} = W_ils;
    patt = abs(W_ils' * Aq); patt = patt(:); patt = patt / max(patt);
    err = patt(alpha) - Pd_norm(alpha); rmse.ils(r) = sqrt(mean(err.^2));
    fprintf('ILS: %.4f s, RMSE=%.4e\n', times.ils(r), rmse.ils(r));
end

% Summary
fprintf('\n=== Summary (avg over %d runs) ===\n', nRuns);
for m = 1:length(methods)
    name = methods{m};
    fprintf(' %6s: time = %.4f s (std %.4f), RMSE = %.4e (std %.4e)\n', name, mean(times.(name)), std(times.(name)), mean(rmse.(name)), std(rmse.(name)));
end

% Save results
resFile = 'time_compare_pso_variants_results.mat';
save(resFile, 'times', 'rmse', 'bests', 'costs', 'methods');
fprintf('\nSaved results to %s\n', resFile);

% Also write CSV summary
csvFile = 'time_compare_pso_variants_summary.csv';
fid = fopen(csvFile,'w');
fprintf(fid, 'method,mean_time,std_time,mean_rmse,std_rmse\n');
for m=1:length(methods)
    name = methods{m};
    fprintf(fid, '%s,%.6f,%.6f,%.6e,%.6e\n', name, mean(times.(name)), std(times.(name)), mean(rmse.(name)), std(rmse.(name)));
end
fclose(fid);
fprintf('Wrote CSV summary to %s\n', csvFile);

% Plot example pattern comparison (use first run)
figure; hold on;
plot(eqDir, 10*log10(PdM/max(PdM)), 'm-*');
plot(eqDir, 10*log10(abs(bests.orig{1}'*Aq)/max(abs(bests.orig{1}'*Aq))), 'r');
plot(eqDir, 10*log10(abs(bests.clerc{1}'*Aq)/max(abs(bests.clerc{1}'*Aq))), '--', 'Color', [0,0.45,0.74]);
plot(eqDir, 10*log10(abs(bests.inertia{1}'*Aq)/max(abs(bests.inertia{1}'*Aq))), ':', 'Color', [0.47,0.67,0.19]);
plot(eqDir, 10*log10(abs(bests.ils{1}'*Aq)/max(abs(bests.ils{1}'*Aq))), 'b--');
legend('Desired','PSO orig','PSO clerc','PSO inertia','ILS'); xlabel('Equivalent directions'); ylabel('|A|, dB'); xlim([-1 1]); ylim([-35 1]); grid on;

fprintf('\nDone. Run this script and review %s and %s.\n', resFile, csvFile);
