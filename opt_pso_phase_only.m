function [theta_best, w_best, cost_hist] = opt_pso_phase_only(M, Aq, PdM, alpha, opts)
% opt_pso_phase_only - Phase-only PSO optimizer
% Usage:
%   opts = struct('swarmSize',60,'maxIter',200,'w',0.7,'c1',1.5,'c2',1.5,'verbose',true);
%   [theta_best, w_best, cost_hist] = opt_pso_phase_only(M, Aq, PdM, alpha, opts);
%
% Description:
%   Minimizes the squared error between the normalized magnitude pattern of
%   a phase-only beamforming vector and the desired pattern PdM on indices
%   `alpha` using a classical PSO loop. Returns the optimal phase vector
%   `theta_best` (Mx1), the corresponding beamforming vector `w_best` and
%   `cost_hist` containing best cost per iteration.

% Default options
if ~exist('opts','var'); opts = struct(); end
if ~isfield(opts,'swarmSize'), opts.swarmSize = 40; end
if ~isfield(opts,'maxIter'), opts.maxIter = 200; end
if ~isfield(opts,'w'), opts.w = 0.7; end
if ~isfield(opts,'c1'), opts.c1 = 1.5; end
if ~isfield(opts,'c2'), opts.c2 = 1.5; end
if ~isfield(opts,'quantLevels'), opts.quantLevels = 0; end
if ~isfield(opts,'verbose'), opts.verbose = false; end

L = opts.swarmSize; dim = M;
% Position bounds for phases: [-pi, pi]
lb = -pi * ones(1,dim); ub = pi * ones(1,dim);

% Initialize particles
X = (lb + (ub-lb).*rand(L,dim)); % positions (phases)
V = 0.1*(ub-lb).*randn(L,dim); % velocities
pbest = X; pbest_cost = inf(L,1);
[gbest_cost, idx] = min(pbest_cost); gbest = zeros(1,dim);

cost_hist = zeros(opts.maxIter,1);

% Precompute normalized desired pattern on alpha
Pd_norm = PdM / max(PdM);
Pd_norm = Pd_norm(:);

for iter = 1:opts.maxIter
    for i = 1:L
        theta_i = X(i,:).'; % Mx1
        w_i = (1/sqrt(M)) * exp(1j*theta_i); % column vector
        patt = abs(w_i' * Aq); patt = patt(:);
        patt_norm = patt / max(patt);
        err = patt_norm(alpha) - Pd_norm(alpha);
        cost = norm(err).^2;
        if cost < pbest_cost(i)
            pbest_cost(i) = cost;
            pbest(i,:) = X(i,:);
        end
    end
    % update gbest
    [cur_best_cost, idx] = min(pbest_cost);
    if iter==1 || cur_best_cost < gbest_cost
        gbest_cost = cur_best_cost;
        gbest = pbest(idx,:);
    end
    % Save cost history
    cost_hist(iter) = gbest_cost;

    % PSO velocity and position update
    r1 = rand(L,dim); r2 = rand(L,dim);
    V = opts.w.*V + opts.c1.*r1.*(pbest - X) + opts.c2.*r2.*(repmat(gbest,L,1) - X);
    X = X + V;
    % enforce bounds
    X = max(X, repmat(lb, L, 1)); X = min(X, repmat(ub, L, 1));

    if opts.verbose && (mod(iter, max(1,round(opts.maxIter/10)))==0)
        fprintf('Iter %d/%d, best cost = %.4e\n', iter, opts.maxIter, gbest_cost);
    end
end

% Final solution
theta_best = gbest(:);
if opts.quantLevels > 1
    levels = linspace(-pi, pi, opts.quantLevels);
    [~, idx] = min(abs(theta_best - levels.'), [], 1);
    theta_best = levels(idx).';
end
w_best = (1/sqrt(M)) * exp(1j*theta_best);

end
