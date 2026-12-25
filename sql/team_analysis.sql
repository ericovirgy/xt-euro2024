-- Per-match team progression and chance quality.
SELECT team, matches, ROUND(xt_added, 3) AS xt_added, ROUND(prog_passes, 1) AS prog_passes,
       ROUND(prog_carries, 1) AS prog_carries, ROUND(open_play_xg, 2) AS open_play_xg
FROM team_summary
ORDER BY xt_added DESC;
