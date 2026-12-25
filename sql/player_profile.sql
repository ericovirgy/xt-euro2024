-- One player's percentiles within position group. Change the name in the WHERE clause.
SELECT p.player, p.team, p.role, ROUND(p.minutes) AS minutes,
       ROUND(q.xt_added) AS xt_pct, ROUND(q.prog_passes) AS prog_passes_pct,
       ROUND(q.prog_carries) AS prog_carries_pct, ROUND(q.key_passes) AS key_passes_pct,
       ROUND(q.tackles_int_padj) AS tackles_int_pct, ROUND(q.recoveries) AS recoveries_pct
FROM player_metrics p
JOIN player_percentiles q USING (player_id)
WHERE p.player LIKE '%Kimmich%';
