% pso_eval.m - small helpers for PSO phase-only evaluation
% Usage:
%   [patt_norm, patt_lin] = pso_pattern(theta, M, Aq)
%   cost = pso_cost(theta, M, Aq, PdM, alpha)
%   theta_q = pso_quantize(theta, L)

function [patt_norm, patt_lin] = pso_pattern(theta, M, Aq)
% pso_pattern - returns normalized magnitude pattern and raw linear pattern
%   theta - Mx1 vector of phases (radians)
%   patt_lin - linear magnitude pattern (not normalized)
%   patt_norm - patt_lin normalized by its maximum
w = (1/sqrt(M)) * exp(1j * theta(:));
patt_lin = abs(w' * Aq);
patt_norm = patt_lin / max(patt_lin);
end

function cost = pso_cost(theta, M, Aq, PdM, alpha)
% pso_cost - computes squared error between normalized pattern and PdM on alpha
[Pn, ~] = pso_pattern(theta, M, Aq);
Pd_norm = PdM / max(PdM);
err = Pn(alpha).' - Pd_norm(alpha);
cost = norm(err).^2;
end

function theta_q = pso_quantize(theta, L)
% pso_quantize - quantize phases to L uniform levels in [-pi, pi]
if L <= 1
    theta_q = theta;
    return;
end
levels = linspace(-pi, pi, L);
[~, idx] = min(abs(theta(:) - levels'), [], 1);
theta_q = levels(idx)';
end

% Expose functions to be used externally
% Usage examples:
%   [patt_norm, patt_lin] = pso_pattern(theta, M, Aq)
%   cost = pso_cost(theta, M, Aq, PdM, alpha)
%   theta_q = pso_quantize(theta, L)
