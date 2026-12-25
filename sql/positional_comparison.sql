-- Position-group averages, to read a player's numbers in context.
SELECT family, COUNT(*) AS players,
       ROUND(AVG(xt_added), 3) AS xt_added_p90, ROUND(AVG(prog_passes), 2) AS prog_passes_p90,
       ROUND(AVG(prog_carries), 2) AS prog_carries_p90, ROUND(AVG(npxg), 3) AS npxg_p90,
       ROUND(AVG(pressures_padj), 2) AS pressures_padj_p90
FROM player_metrics
WHERE minutes >= 270 AND family <> 'GK'
GROUP BY family;
