-- Players per cluster with the verdict on how much the grouping can be trusted.
SELECT c.family, c.cluster, c.cluster_name, r.verdict, p.player, p.team
FROM cluster_players c
JOIN cluster_profiles r USING (family, cluster)
JOIN player_metrics p USING (player_id)
ORDER BY c.family, c.cluster, p.player;
