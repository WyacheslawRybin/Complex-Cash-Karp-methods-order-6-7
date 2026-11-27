% Figures of "Complex Cash-Karp Pairs of Orders Six and Seven" (paper_v2).
% One section per figure; run a section with Ctrl+Enter or by  skel.py render fig:<name>.
% Inputs: csv/ written by code/export_csv.py (python export_csv.py from the code folder).
%   pareto_<p>_points.csv   maxcoef, E                    end points of the descents, p = 6, 7
%   pareto_<p>_pairs.csv    name, complex, maxcoef, E     the pairs of Table tab:tableaux (complex = 1/0)
%   measured_<p>.csv        problem, one column per pair "name|c" or "name|r": C / C_opt, NaN = not converged
%   wp_<p>_<problem>.csv    name, complex, tol, err, nfev  variable-step runs, one row per tolerance
% Output: figs/fig_pareto.pdf, figs/fig_measured.pdf, figs/fig_wp.pdf (natural size, full text width 18.4 cm,
% included in LaTeX without width=). Run from this folder.

%% Fig. pareto — leading error constant versus coefficient size
root = pwd;   % run from the matlab folder of the repository
col = containers.Map( ...
    {'CCK6-opt(5)','CCK7-opt(6)','CCK6-s(5)','CCK7-s(6)','CRK6-opt(4)','CRK7-opt(5)','RK6-opt(4)','DP6(5)', ...
     'Verner6(5)','Verner7(6)','Vern6(5)','Vern7(6)'}, ...
    {'#2a78d6','#2a78d6','#eb6834','#eb6834','#1baf7a','#1baf7a','#eda100','#e87ba4','#008300','#008300', ...
     '#6250d6','#6250d6'});
mk = containers.Map( ...
    {'CCK6-opt(5)','CCK7-opt(6)','CCK6-s(5)','CCK7-s(6)','CRK6-opt(4)','CRK7-opt(5)','RK6-opt(4)','DP6(5)', ...
     'Verner6(5)','Verner7(6)','Vern6(5)','Vern7(6)'}, {'o','o','s','s','d','d','v','^','<','<','>','>'});
hex = @(h) sscanf(h(2:end), '%2x%2x%2x', [1 3]) / 255;
fig = figure('Units', 'centimeters', 'Position', [2 2 18.4 8.2], 'Color', 'w');
tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
tags = {'(a) order six', '(b) order seven'};
for q = 1:2
    p = 5 + q;
    P = readmatrix(fullfile(root, 'csv', sprintf('pareto_%d_points.csv', p)));
    T = readtable(fullfile(root, 'csv', sprintf('pareto_%d_pairs.csv', p)), 'TextType', 'string');
    ax = nexttile(tl); hold(ax, 'on');
    set(ax, 'XScale', 'log', 'YScale', 'log', 'FontName', 'Times New Roman', 'FontSize', 9, ...
        'XColor', [0.32 0.32 0.31], 'YColor', [0.32 0.32 0.31], 'LineWidth', 0.5, 'Box', 'off');
    grid(ax, 'on'); ax.GridColor = [0.85 0.85 0.83]; ax.GridAlpha = 1; ax.MinorGridLineStyle = 'none';
    h = gobjects(0); lab = {};
    h(end+1) = scatter(ax, P(:,1), P(:,2), 6, [0.74 0.74 0.72], 'filled'); lab{end+1} = 'descent end points';
    % constrained minimum E_min(B) over all descents, the CCK pairs included (they are end points of descents)
    own = startsWith(T.name, 'CCK');
    xs = [P(:,1); T.maxcoef(own)]; ys = [P(:,2); T.E(own)];
    B = logspace(log10(0.4), log10(400), 600); Em = nan(size(B));
    for i = 1:numel(B)
        v = ys(xs <= B(i) * (1 + 1e-9)); if ~isempty(v), Em(i) = min(v); end
    end
    h(end+1) = stairs(ax, B, Em, 'Color', [0.04 0.04 0.04], 'LineWidth', 0.9); lab{end+1} = '$E_{\min}(B)$';
    for i = 1:height(T)
        c = hex(col(T.name(i)));
        if T.complex(i) == 1, fc = c; else, fc = 'w'; end
        h(end+1) = plot(ax, T.maxcoef(i), T.E(i), mk(T.name(i)), 'MarkerSize', 5.5, 'MarkerFaceColor', fc, ...
            'MarkerEdgeColor', c, 'LineWidth', 0.9, 'LineStyle', 'none'); %#ok<SAGROW>
        lab{end+1} = char(T.name(i)); %#ok<SAGROW>
    end
    xlim(ax, [0.4 400]);
    if p == 6, ylim(ax, [1e-6 6e-3]); else, ylim(ax, [7e-6 1.6e-3]); end   % no tick label at the top edge
    xlabel(ax, '$\max|\mathrm{coef}|$', 'Interpreter', 'latex', 'FontSize', 9.5);
    ylabel(ax, sprintf('$E_{%d}$', p + 1), 'Interpreter', 'latex', 'FontSize', 9.5);
    title(ax, tags{q}, 'FontName', 'Times New Roman', 'FontSize', 9, 'FontWeight', 'normal', ...
        'HorizontalAlignment', 'left');
    ax.TitleHorizontalAlignment = 'left';
    lg = legend(ax, h, lab, 'Interpreter', 'latex', 'FontSize', 7.5, 'Location', 'southoutside', 'Box', 'off', ...
        'Orientation', 'horizontal', 'NumColumns', 3);
    lg.ItemTokenSize = [10 8];
end
exportgraphics(fig, fullfile(root, 'figs', 'fig_pareto.pdf'), 'ContentType', 'vector');
exportgraphics(fig, fullfile(root, 'figs', 'fig_pareto.png'), 'Resolution', 300);
close(fig);

%% Fig. measured — measured error constants relative to the -opt pair
root = pwd;   % run from the matlab folder of the repository
col = containers.Map( ...
    {'CCK6-s(5)','CCK7-s(6)','CRK6-opt(4)','CRK7-opt(5)','RK6-opt(4)','DP6(5)','Verner6(5)','Verner7(6)', ...
     'Vern6(5)','Vern7(6)'}, ...
    {'#eb6834','#eb6834','#1baf7a','#1baf7a','#eda100','#e87ba4','#008300','#008300','#6250d6','#6250d6'});
hex = @(h) sscanf(h(2:end), '%2x%2x%2x', [1 3]) / 255;
plab = containers.Map({'quadratic','exponential','nonautonomous','VanderPol','Rossler','Bouali','Lorenz05', ...
    'Lorenz5','Kepler','RigidBody','Brusselator'}, {'$y''=-y^2$','$y''=-e^y$','non-aut.','Van der Pol', ...
    'R\"ossler','Bouali','Lorenz, $T=0.5$','Lorenz, $T=5$','Kepler','rigid body','Brusselator'});
fig = figure('Units', 'centimeters', 'Position', [2 2 18.4 7.4], 'Color', 'w');
tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
tags = {'(a) order six, relative to CCK6-opt(5)', '(b) order seven, relative to CCK7-opt(6)'};
for q = 1:2
    p = 5 + q;
    fid = fopen(fullfile(root, 'csv', sprintf('measured_%d.csv', p)), 'r', 'n', 'UTF-8');
    hdr = strsplit(fgetl(fid), ','); fclose(fid);
    M = readtable(fullfile(root, 'csv', sprintf('measured_%d.csv', p)), 'TextType', 'string', ...
        'VariableNamingRule', 'preserve');
    probs = M{:, 1}; V = M{:, 2:end}; names = hdr(2:end); n = numel(names);
    ax = nexttile(tl); hold(ax, 'on');
    set(ax, 'YScale', 'log', 'FontName', 'Times New Roman', 'FontSize', 9, 'XColor', [0.32 0.32 0.31], ...
        'YColor', [0.32 0.32 0.31], 'LineWidth', 0.5, 'Box', 'off', 'TickLabelInterpreter', 'latex');
    grid(ax, 'on'); ax.XGrid = 'off'; ax.GridColor = [0.85 0.85 0.83]; ax.GridAlpha = 1;
    ax.YMinorGrid = 'off';
    w = 0.82 / n; x = 1:numel(probs); h = gobjects(1, n); lab = cell(1, n);
    for k = 1:n
        parts = strsplit(names{k}, '|'); nm = parts{1}; c = hex(col(nm));
        if parts{2} == 'c', fc = c; else, fc = 'w'; end
        xk = x + (k - (n + 1) / 2) * w;
        h(k) = bar(ax, xk, V(:, k), w * 0.86, 'BaseValue', 1, 'FaceColor', fc, 'EdgeColor', c, 'LineWidth', 0.7);
        lab{k} = nm;
    end
    plot(ax, [0.4 numel(probs) + 0.6], [1 1], 'Color', [0.04 0.04 0.04], 'LineWidth', 0.8, 'HandleVisibility', 'off');
    xlim(ax, [0.4 numel(probs) + 0.6]); ylim(ax, [1e-4 1e2]);
    xticks(ax, x); xticklabels(ax, cellfun(@(s) plab(s), cellstr(probs), 'UniformOutput', false));
    xtickangle(ax, 40);
    if q == 1, ylabel(ax, '$C\,/\,C_{\mathrm{opt}}$', 'Interpreter', 'latex', 'FontSize', 9.5); end
    title(ax, tags{q}, 'FontName', 'Times New Roman', 'FontSize', 9, 'FontWeight', 'normal', ...
        'HorizontalAlignment', 'left');
    ax.TitleHorizontalAlignment = 'left';
    lg = legend(ax, h, lab, 'FontName', 'Times New Roman', 'FontSize', 7.5, 'Location', 'southoutside', ...
        'Orientation', 'horizontal', 'Box', 'off', 'NumColumns', 3);
    lg.ItemTokenSize = [10 8];
end
exportgraphics(fig, fullfile(root, 'figs', 'fig_measured.pdf'), 'ContentType', 'vector');
exportgraphics(fig, fullfile(root, 'figs', 'fig_measured.png'), 'Resolution', 300);
close(fig);

%% Fig. wp — work-precision diagrams with step-size control
root = pwd;   % run from the matlab folder of the repository
col = containers.Map( ...
    {'CCK6-opt(5)','CCK7-opt(6)','CCK6-s(5)','CCK7-s(6)','CRK6-opt(4)','CRK7-opt(5)','RK6-opt(4)','DP6(5)', ...
     'Verner6(5)','Verner7(6)','Vern6(5)','Vern7(6)'}, ...
    {'#2a78d6','#2a78d6','#eb6834','#eb6834','#1baf7a','#1baf7a','#eda100','#e87ba4','#008300','#008300', ...
     '#6250d6','#6250d6'});
ls = containers.Map( ...
    {'CCK6-opt(5)','CCK7-opt(6)','CCK6-s(5)','CCK7-s(6)','CRK6-opt(4)','CRK7-opt(5)','RK6-opt(4)','DP6(5)', ...
     'Verner6(5)','Verner7(6)','Vern6(5)','Vern7(6)'}, {'-','-','-','-','-.','-.','--',':','--','--',':',':'});
hex = @(h) sscanf(h(2:end), '%2x%2x%2x', [1 3]) / 255;
probs = {'VanderPol', 'Kepler', 'Lorenz5', 'Arenstorf'};
ptitle = {'Van der Pol', 'Kepler, $e=0.5$', 'Lorenz, $T=5$', 'Arenstorf orbit'};
fig = figure('Units', 'centimeters', 'Position', [2 2 18.4 10.2], 'Color', 'w');
tl = tiledlayout(fig, 2, 5, 'TileSpacing', 'compact', 'Padding', 'compact');   % column 5: legends
for row = 1:2
    p = 5 + row;
    for cidx = 1:4
        T = readtable(fullfile(root, 'csv', sprintf('wp_%d_%s.csv', p, probs{cidx})), 'TextType', 'string');
        ax = nexttile(tl, (row - 1) * 5 + cidx); hold(ax, 'on');
        set(ax, 'XScale', 'log', 'YScale', 'log', 'XDir', 'reverse', 'FontName', 'Times New Roman', ...
            'FontSize', 8.5, 'XColor', [0.32 0.32 0.31], 'YColor', [0.32 0.32 0.31], 'LineWidth', 0.5, 'Box', 'off');
        grid(ax, 'on'); ax.GridColor = [0.85 0.85 0.83]; ax.GridAlpha = 1; ax.MinorGridLineStyle = 'none';
        names = unique(T.name, 'stable'); h = gobjects(1, numel(names));
        for k = 1:numel(names)
            r = T(T.name == names(k), :);
            lw = 1.0; if contains(names(k), '-opt(5)') || contains(names(k), '-opt(6)'), lw = 1.7; end
            if startsWith(names(k), 'CRK'), lw = 1.0; end
            h(k) = plot(ax, r.err, r.nfev, 'Color', hex(col(names(k))), 'LineStyle', ls(names(k)), 'LineWidth', lw);
        end
        yl = ylim(ax);
        plot(ax, [1e-8 1e-8], yl, ':', 'Color', [0.32 0.32 0.31], 'LineWidth', 0.6, 'HandleVisibility', 'off');
        ylim(ax, yl); xlim(ax, [1e-16 10]); xticks(ax, [1e-12 1e-6 1]); xtickangle(ax, 0);
        title(ax, ptitle{cidx}, 'Interpreter', 'latex', 'FontSize', 9, 'FontWeight', 'normal');
        if row == 2, xlabel(ax, 'error at $T$', 'Interpreter', 'latex', 'FontSize', 9); end
        if cidx == 1
            if p == 6, yt = 'evaluations, order six'; else, yt = 'evaluations, order seven'; end
            ylabel(ax, yt, 'FontName', 'Times New Roman', 'FontSize', 9);
            lg = legend(ax, h, cellstr(names), 'FontName', 'Times New Roman', 'FontSize', 7.5, 'Box', 'off');
            lg.Layout.Tile = row * 5;
            lg.ItemTokenSize = [18 8];
        end
    end
end
exportgraphics(fig, fullfile(root, 'figs', 'fig_wp.pdf'), 'ContentType', 'vector');
exportgraphics(fig, fullfile(root, 'figs', 'fig_wp.png'), 'Resolution', 300);
close(fig);
