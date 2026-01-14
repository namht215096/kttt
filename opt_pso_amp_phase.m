function [a_best, theta_best, w_best, cost_hist] = opt_pso_amp_phase(M, Aq, PdM, alpha, opts)
% opt_pso_amp_phase - PSO optimizer for amplitude + phase (2M variables)
%
% Decision variables per particle:
%   a     : M amplitudes
%   theta : M phases
% Beamforming vector:
%   w = a .* exp(1j*theta); then normalized to unit norm (power constraint)
%
% Cost:
%   squared error between normalized magnitude pattern and desired PdM
%   on indices alpha (same spirit as opt_pso_phase_only.m).
%
% Options (fields in opts):
%   swarmSize     : #particles (default 60)
%   maxIter       : #iterations (default 120)
%   w             : inertia (default 0.7)
%   c1, c2        : cognitive/social (default 1.5)
%   aMin, aMax    : amplitude bounds (default 0..1)
%   ampQuantLevels: 0/1 => no quant, >1 => uniform quantization levels
%   phQuantLevels : 0/1 => no quant, >1 => uniform quantization levels in [-pi,pi]
%   verbose       : true/false
%
% Returns:
%   a_best, theta_best : Mx1
%   w_best             : Mx1 complex, unit-norm
%   cost_hist          : best cost per iteration

if ~exist('opts','var'); opts = struct(); end
if ~isfield(opts,'swarmSize'), opts.swarmSize = 60; end
if ~isfield(opts,'maxIter'), opts.maxIter = 120; end
if ~isfield(opts,'w'), opts.w = 0.7; end
if ~isfield(opts,'c1'), opts.c1 = 1.5; end
if ~isfield(opts,'c2'), opts.c2 = 1.5; end
if ~isfield(opts,'aMin'), opts.aMin = 0.0; end
if ~isfield(opts,'aMax'), opts.aMax = 1.0; end
if ~isfield(opts,'ampQuantLevels'), opts.ampQuantLevels = 0; end
if ~isfield(opts,'phQuantLevels'),  opts.phQuantLevels  = 0; end
if ~isfield(opts,'verbose'), opts.verbose = false; end

L   = opts.swarmSize;
dim = 2*M;

% Bounds: [a(1..M), theta(1..M)]
lb = [opts.aMin*ones(1,M), -pi*ones(1,M)];
ub = [opts.aMax*ones(1,M),  pi*ones(1,M)];

% Initialize particles
X = lb + (ub-lb).*rand(L,dim);
V = 0.1*(ub-lb).*randn(L,dim);

pbest = X;
pbest_cost = inf(L,1);
gbest = X(1,:);
gbest_cost = inf;

cost_hist = zeros(opts.maxIter,1);

% Desired pattern normalization
Pd_norm = PdM(:) / max(PdM);

% --- helper: decode particle into w (unit norm) ---
    function [a, th, w] = decode_to_w(xrow)
        a  = xrow(1:M).';
        th = xrow(M+1:end).';
        % optional quantization
        if opts.ampQuantLevels > 1
            levelsA = linspace(opts.aMin, opts.aMax, opts.ampQuantLevels);
            [~, idxA] = min(abs(a - levelsA.'), [], 1);
            a = levelsA(idxA).';
        end
        if opts.phQuantLevels > 1
            levelsP = linspace(-pi, pi, opts.phQuantLevels);
            [~, idxP] = min(abs(th - levelsP.'), [], 1);
            th = levelsP(idxP).';
        end

        w = a .* exp(1j*th);
        nrm = norm(w);
        if nrm < 1e-12
            % fallback (avoid NaN)
            w = (1/sqrt(M))*ones(M,1);
        else
            w = w / nrm; % power constraint
        end
    end

% --- helper: cost function ---
    function c = cost_fun(xrow)
        [~, ~, w] = decode_to_w(xrow);
        patt = abs(w' * Aq); patt = patt(:);
        patt_norm = patt / max(patt);
        err = patt_norm(alpha) - Pd_norm(alpha);
        c = norm(err).^2;
    end

for iter = 1:opts.maxIter
    % Evaluate swarm
    for i = 1:L
        c = cost_fun(X(i,:));
        if c < pbest_cost(i)
            pbest_cost(i) = c;
            pbest(i,:) = X(i,:);
        end
    end

    % Update global best
    [cur_best, idx] = min(pbest_cost);
    if iter == 1 || cur_best < gbest_cost
        gbest_cost = cur_best;
        gbest = pbest(idx,:);
    end

    cost_hist(iter) = gbest_cost;

    % Velocity + position update
    r1 = rand(L,dim); r2 = rand(L,dim);
    V = opts.w.*V + opts.c1.*r1.*(pbest - X) + opts.c2.*r2.*(repmat(gbest,L,1) - X);
    X = X + V;

    % Enforce bounds
    X = max(X, repmat(lb, L, 1));
    X = min(X, repmat(ub, L, 1));

    if opts.verbose && (mod(iter, max(1,round(opts.maxIter/10)))==0)
        fprintf('Iter %d/%d, best cost = %.4e\n', iter, opts.maxIter, gbest_cost);
    end
end

% Final decode
[a_best, theta_best, w_best] = decode_to_w(gbest);

end
