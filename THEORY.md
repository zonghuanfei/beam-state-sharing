# Checkpoint placement and balanced replay

Consider the history of a recurrent matrix updated along a beam tree. Each stored transition has exactly one parent. Two readers can reuse a transition only when its record identity agrees, including the generation step and slot. The objective below counts logical operations. It excludes cache behavior, register occupancy, construction of the schedule and downstream model scoring.

## One write per cohort

A log holds $2K$ nominal records between the old checkpoint and the active frontier. For reader $i$, let $a_j(i)$ denote its record at depth $j$. Define

$$
G_j(i)=\{r:a_j(r)=a_j(i)\},\qquad
d_i=\max\{j\in[K,2K]:G_j(i)=G_K(i)\}.
$$

Keep the cohorts fixed at depth $K$. Allow a single matrix per cohort, built only from records shared by all its members. The common prefix ends at $d_i$, since each record has one parent and membership can only shrink with depth. A deeper write would include distinct transitions whose states could differ. Writing at $d_i$ therefore minimizes the number $2K-d_i$ of remaining records for every path. The next nominal cut advances by $K$, so even the largest extra advance stays within the next window. The rolling experiments use $K=4$.

## Pairs of readers

Readers of different old checkpoints are handled separately. A refresh limits shared replay to the nominal write boundary. Ordinary steps allow the remaining common history. For each eligible operation $e$ (a root load or a transition), let $n_e$ be the number of readers requiring it. With pairs and singletons, the minimum shareable cost for nonnegative weights is

$$
C_{\min}=\sum_e w_e\left\lceil n_e/2\right\rceil.
$$

Each execution can serve at most two readers. Pair unmatched readers bottom-up in the prefix tree, including readers that end at the current node. Every subtree then leaves at most one unmatched reader, so exactly $\lfloor n_e/2\rfloor$ pairs form inside it. That realizes the lower bound at every edge and root at once. Private suffixes still run on their respective branches.

## Avoiding double counting

In old-checkpoint group $g$, let $n_g$ be the active reader count and $z_g$ the number of additional records already folded. Let $P$ pair all but at most one reader per group. Provided the extra prefix lies within the shareable interval, the number of saved replay operations is

$$
R(P,0)-R(P,z)=\sum_g z_g\left\lceil n_g/2\right\rceil.
$$

Each pair or singleton previously replayed this prefix once. Removing it changes no remaining suffix. The savings are independent of the saturated matching, so the difference in replay counts between any two such matchings is unchanged. Counting $n_g z_g$ after pairing would count some savings twice. The [measured 24-step counts](results/paper/operations.csv) exhibit the same 3,281-update reduction for adjacent and ancestry pairs.

## Balanced groups of power-of-two size

Start all $B$ readers from a common root, with $m=2^h$ dividing $B$. Each execution group is a perfect binary tree on $m$ readers. A node can perform an update once for all its leaves only if they all require it. Distinct groups exchange no intermediate matrices. The root takes $B/m$ loads. For each update the tight number of executions is

$$
c_e=n_e-\sum_{j=1}^{h}\left\lfloor n_e/2^j\right\rfloor
=\left\lfloor n_e/m\right\rfloor+\operatorname{popcount}(n_e\bmod m).
$$

Begin with a separate execution for every leaf. Each merge of two fully contained child subtrees saves one execution. At level $j$, each such merge consumes $2^j$ distinct readers. At most $\lfloor n_e/2^j\rfloor$ merges fit.

For attainment, pair deepest common histories first. Contract each pair to one unit ending at the pair's last common record. In the next round, repeat the same bottom-up operation on units. Each subtree leaves at most one unit unmatched per round. If the subtree initially contains $n_e$ readers, induction gives exactly $\lfloor n_e/2^j\rfloor$ fully contained units after round $j$. This reaches all bounds simultaneously. Writing $n_e$ as full groups plus a remainder and expanding the remainder in binary gives the population-count form.

Doubling the group size saves a further $\lfloor n_e/(2m)\rfloor$ executions. Larger groups can serialize independent work. No timing order follows from this identity. For three of four readers, the rule needs a pair and a singleton. An unrestricted three-reader node could use just one execution.

## Scope of the evidence

Longest-common-prefix grouping has precedents, including [Bundling](https://zibada.guru/gcj/ks2020a/problems/). Deferred writes, versioned states and ancestor logs also have prior implementations. The statements here specify the budgets, eligible operations, balanced execution structure and overlap relevant to this decoder.

[Frontier.lean](Frontier.lean) proves supporting mask, scan and counting lemmas under nesting assumptions. [nested_check.py](nested_check.py) solves small balanced instances by exhaustive subset search with two sets of weights. The hierarchical construction above is a paper proof. No machine-checked correctness claim is made for the CUDA kernels.
