function [theta_best, w_best, cost_hist] = opt_pso_clerc(M, Aq, PdM, alpha, opts)
% opt_pso_clerc - PSO with Clerc constriction coefficient
% Usage: opts.swarmSize, opts.maxIter, opts.c1, opts.c2, opts.quantLevels

if ~exist('opts','var'); opts = struct(); end
if ~isfield(opts,'swarmSize'), opts.swarmSize = 40; end
if ~isfield(opts,'maxIter'), opts.maxIter = 200; end
if ~isfield(opts,'c1'), opts.c1 = 2.05; end
if ~isfield(opts,'c2'), opts.c2 = 2.05; end
if ~isfield(opts,'quantLevels'), opts.quantLevels = 0; end
if ~isfield(opts,'verbose'), opts.verbose = false; end

L = opts.swarmSize; dim = M;
lb = -pi * ones(1,dim); ub = pi * ones(1,dim);

X = (lb + (ub-lb).*rand(L,dim));
V = 0.1*(ub-lb).*randn(L,dim);
pbest = X; pbest_cost = inf(L,1);
[gbest_cost, idx] = min(pbest_cost); gbest = zeros(1,dim);

cost_hist = zeros(opts.maxIter,1);
Pd_norm = PdM / max(PdM); Pd_norm = Pd_norm(:);

phi = opts.c1 + opts.c2;
if phi <= 4
    chi = 1; % fallback
else
    chi = 2 / (phi - 2 + sqrt(phi^2 - 4*phi));
end

for iter = 1:opts.maxIter
    for i = 1:L
        theta_i = X(i,:).';
        w_i = (1/sqrt(M)) * exp(1j*theta_i);
        patt = abs(w_i' * Aq); patt = patt(:);
        patt_norm = patt / max(patt);
        err = patt_norm(alpha) - Pd_norm(alpha);
        cost = norm(err).^2;
        if cost < pbest_cost(i)
            pbest_cost(i) = cost; pbest(i,:) = X(i,:);
        end
    end
    [cur_best_cost, idx] = min(pbest_cost);
    if iter==1 || cur_best_cost < gbest_cost
        gbest_cost = cur_best_cost; gbest = pbest(idx,:);
    end
    cost_hist(iter) = gbest_cost;

    r1 = rand(L,dim); r2 = rand(L,dim);
    V = chi .* ( V + opts.c1.*r1.*(pbest - X) + opts.c2.*r2.*(repmat(gbest,L,1) - X) );
    X = X + V;
    X = max(X, repmat(lb, L, 1)); X = min(X, repmat(ub, L, 1));

    if opts.verbose && (mod(iter, max(1,round(opts.maxIter/10)))==0)
        fprintf('Iter %d/%d, chi=%.3f, best cost = %.4e\n', iter, opts.maxIter, chi, gbest_cost);
    end
end

theta_best = gbest(:);
if opts.quantLevels > 1
    levels = linspace(-pi, pi, opts.quantLevels);
    [~, idxq] = min(abs(theta_best - levels.'), [], 1);
    theta_best = levels(idxq).';
end
w_best = (1/sqrt(M)) * exp(1j*theta_best);
end
