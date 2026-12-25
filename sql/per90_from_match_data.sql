-- Rebuild per-90 indicators from the player-match fact table (independent of the Python code).
SELECT p.player, p.team, COUNT(*) AS appearances, ROUND(SUM(m.minutes)) AS minutes,
       ROUND(90.0 * SUM(m.prog_passes) / SUM(m.minutes), 2)  AS prog_passes_p90,
       ROUND(90.0 * SUM(m.prog_carries) / SUM(m.minutes), 2) AS prog_carries_p90,
       ROUND(90.0 * SUM(m.key_passes) / SUM(m.minutes), 2)   AS key_passes_p90,
       ROUND(90.0 * SUM(m.npxg) / SUM(m.minutes), 3)         AS npxg_p90,
       ROUND(100.0 * SUM(m.passes_completed) / NULLIF(SUM(m.passes), 0), 1) AS pass_pct
FROM player_match m
JOIN players p USING (player_id)
WHERE m.minutes > 0
GROUP BY m.player_id
HAVING SUM(m.minutes) >= 270
ORDER BY prog_passes_p90 DESC;
