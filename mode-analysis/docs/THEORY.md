# Physical lead-mode analysis

This analysis concerns elastic harmonic phonon scattering. Its channels are
propagating Bloch modes of the periodic leads. It uses the supplied harmonic
model and its mass weighting; it does not modify force constants, replace the
harmonic transport calculation, or introduce a reduced mode-space solver.

## Lead modes and flux

At a fixed transverse wavevector, write the mass-weighted lead blocks as
`D0` and `D1`, where `D1` couples cell `n` to cell `n+1`. With cell length
`a`, use the convention

\[
 D(k)=D_0+D_1\lambda+D_1^\dagger\lambda^{-1},\qquad
 \lambda=e^{ika},\qquad D(k)u=\omega^2u.
\]

The cell must contain the full harmonic coupling range so that only adjacent
cells couple. A larger principal layer changes the folded Brillouin zone and
the number of branches; it does not change the underlying material.

The fixed-frequency problem is a quadratic eigenvalue problem. One possible
generalized pencil is

\[
 \begin{pmatrix}\omega^2I-D_0&-D_1^\dagger\\I&0\end{pmatrix}
 \begin{pmatrix}\lambda u\\u\end{pmatrix}
 =\lambda
 \begin{pmatrix}D_1&0\\0&I\end{pmatrix}
 \begin{pmatrix}\lambda u\\u\end{pmatrix}.
\]

This form does not require inversion of the intercell coupling. Singular
couplings can produce zero or infinite generalized eigenvalues. They require
explicit classification and residual checks; they are not ordinary open
transport channels.

For a propagating mode on the real frequency axis, normalize `u` by
`u†u = 1`. The longitudinal group velocity is

\[
 v_z=\frac{a}{2\omega}\,
 u^\dagger i(D_1\lambda-D_1^\dagger\lambda^*)u.
\]

Its sign determines propagation direction. The phase of `lambda` alone does
not determine that direction. Evanescent solutions are needed in interface
matching but carry no asymptotic propagating flux. Only open, nonzero-flux
channels enter the transmission and reflection probability matrices.

Incoming and outgoing refer to motion toward and away from the device,
respectively. They therefore have opposite signs in the two leads when a
single global transport coordinate is used. A code that uses an outward
coordinate separately in each lead must transform its wavevectors and
velocities consistently before reporting them.

## Matching and probabilities

An incident left-lead mode produces a sum of reflected left-lead modes and
transmitted right-lead modes. The matching problem retains the needed
evanescent modes. Expanding the resulting boundary displacement in a complete
outgoing modal basis gives displacement amplitudes `c_ba`. For propagating
channels, the flux-normalized amplitude is

\[
 t_{ba}=\sqrt{\frac{|v_{R,b}|}{|v_{L,a}|}}\,c_{ba}.
\]

This velocity ratio assumes equal longitudinal cell lengths and the stated
cell normalization. In general use the modal flux-current ratio
`sqrt(|J_R,b|/|J_L,a|)`, where
`J = u† i(D1 lambda - D1† lambda*) u = 2 omega v / a`.
The implementation uses this current ratio, so different cell lengths do not
introduce an extra geometric normalization.

Reflection uses the same normalization with the outgoing left-lead velocity.
The reflected field is the total left boundary field minus the incident
field. Omitting this subtraction changes reflection amplitudes and mode
conversion. Equivalent Green-function and wave-function matching formulas
must use the same contact planes, modal dual basis and normalization.

At fixed frequency and transverse wavevector define

\[
 P^{LR}_{ba}=|t_{ba}|^2,\qquad
 \tau_{L,a}=(t^\dagger t)_{aa}=\sum_b P^{LR}_{ba},
 \qquad \mathcal T_{LR}=\sum_a\tau_{L,a}.
\]

Rows of `P` label outgoing right modes; columns label incoming left modes.
`P_ba` is an unconditional fraction of incident flux. It must not be
renormalized by `tau_a`. A conditional distribution among transmitted modes,
if supplied separately, is `P_ba/tau_a` only when `tau_a > 0`.

Define `R_ba = |r_ba|²` and `rho_a = sum_b R_ba`. For an elastic,
nonabsorbing, correctly matched real-axis problem,

\[
 \tau_{L,a}+\rho_{L,a}=1,\qquad
 \mathcal T_{LR}=\operatorname{Tr}
 [\Gamma_R G^r_{RL}\Gamma_L G^a_{LR}].
\]

The right-incoming problem is defined separately. Mode-by-mode reciprocity
requires the time-reversed channels, including reversal of transverse
wavevector. It is not generally an elementwise transpose test at the same
transverse wavevector.

## Physical modes and contact broadening

The lead self-energy and broadening are
`Sigma = V g_surface V†` and `Gamma = i(Sigma - Sigma†)`. In a complete
real-axis outgoing modal representation, the broadening can be expressed
through a flux matrix and the dual modal basis. If `U` contains the complete
outgoing modes and `J = U† Gamma U` has been put in its flux-diagonal basis,
then

\[
 \Gamma=U^{-\dagger} J U^{-1}.
\]

The dual vectors are rows of the inverse full modal matrix. The pseudoinverse
of one normalized column vector is generally not its modal dual when modes
are nonorthogonal. Orthogonal eigenvectors of `Gamma` provide a useful
contact-factor basis, but they do not by themselves identify physical Bloch
wavevectors or polarizations.

Equivalently, when the propagating columns `U_p` span the broadening's open
subspace and `U_p† Gamma U_p = J_p` is positive and flux diagonal, the factor
`B_p = Gamma U_p J_p^(-1/2)` satisfies `B_p B_p† = Gamma`. This formulation
avoids constructing an inverse from individual modes. Its spanning and
factorization residuals still require verification.

Physical propagating modes are defined on the real frequency axis. A contact
evaluated with finite broadening has a broadened spectral response, including
tails from channels that are closed in the real-axis problem. Its `Gamma`
need not be exactly represented by real-axis propagating modes. The actual
contact frequency convention and eta must therefore remain explicit.

Comparison with the original finite-eta Caroli transmission is a numerical
diagnostic. A discrepancy must remain visible. It must not be removed by
rescaling modal probabilities, projecting a contact matrix, clipping a failed
probability, increasing eta, or relaxing a guard. Real-axis modal closure and
agreement with the preserved finite-eta calculation are distinct checks.

## Polarization, phase and degenerate groups

The eigenvector `u` describes mass-weighted displacement. The corresponding
atomic displacement is `u_j / sqrt(M_j)`. For unit Cartesian vector `e`, a
mass-weighted polarization weight can be reported as

\[
 p_e=\frac{\sum_j|e^\dagger u_j|^2}{\sum_j\|u_j\|^2}.
\]

Weights along three orthogonal axes sum to one. A displacement-weighted
quantity instead uses `u_j/sqrt(M_j)` in both numerator and denominator and
is a different observable for unequal masses. The convention must be named.
Longitudinal weight along the transport axis is not automatically the same
as longitudinal weight along the complete wavevector. Mixed modes need not
have a unique LA, TA, LO or TO label. Acoustic/optical labels require a stated
branch or symmetry criterion, not a frequency cutoff alone.

An arbitrary phase on a nondegenerate mode changes complex amplitudes but
not their absolute squares. Within a degenerate wavevector subspace, there
is also freedom to rotate the basis. Orthogonalization and flux
diagonalization must be restricted to the same Bloch-eigenvalue group;
mixing modes at different wavevectors changes their physical meaning.

Individual `P_ba`, `tau_a` and polarization weights can change under a
degenerate-group rotation. The total incident-group transmission and the
sum of conversion probabilities between complete input/output groups are
invariant under unitary rotations within those groups. Such group sums are
the suitable quantities for comparisons between runs. A stable sort order
or deterministic phase convention does not remove degeneracy ambiguity.

The eigenvalues of `t†t` are transmission eigenvalues. Their eigenvectors
are coherent combinations of incident lead modes. They are different from
the diagonal entries `tau_a`, which refer to the specified physical Bloch
basis. A central transmission eigenchannel is the device-region scattering
response to such a coherent incident combination; it is not an isolated
device normal mode.

## Folding and exceptional points

Report `theta = arg(lambda)` with its signed phase convention and the
principal-layer length. Using `acos(real(lambda))` loses the wavevector
sign. A principal-layer wavevector is folded into that layer's Brillouin
zone. Unfolded primitive-cell branch labels require an additional validated
unfolding operation. A mode index at one frequency does not by itself track
the same branch at another frequency.

Near a band edge the velocity vanishes and unit-flux normalization becomes
ill conditioned. Near defective or rank-deficient mode bases, modal duals
can also become unreliable. These points require explicit status and
conditioning/residual diagnostics. An unresolved point is not a zero
transmission result. In-band evanescent solutions and genuinely absent
propagating channels must also remain distinguishable from numerical
classification failure.

At exactly zero frequency the velocity expression contains `1/omega` and
the ordinary flux-normalized construction is singular. A validated
one-sided acoustic limit may be used if it is explicitly implemented and
reported. Otherwise zero is unresolved for physical mode normalization.
The harmonic calculation's existing continuous zero-frequency contact and
thermal limits remain its reference. Setting missing modal zero-node data
to zero is not that limit.

## Thermal weighting

For modes incident from the left in a two-terminal elastic problem, the
frequency-resolved net thermal weight is

\[
 j_a(\omega)=\frac{\hbar\omega}{2\pi}
 [n(\omega,T_L)-n(\omega,T_R)]\tau_{L,a}(\omega).
\]

For linear response at temperature `T`, use

\[
 k_a(\omega,T)=\frac{\hbar\omega}{2\pi}
 \frac{\partial n(\omega,T)}{\partial T}\tau_{L,a}(\omega).
\]

The transverse quadrature weights, frequency integration convention and
area normalization must match the original harmonic calculation. There is
no additional group-velocity factor after flux normalization. For cyclic
frequency or energy grids, apply the corresponding integration Jacobian.
The zero-frequency limits of the Bose weights are respectively
`k_B (T_L - T_R)` and `k_B` before the `1/(2 pi)` factor.

Sum modes at each frequency before integration, unless a validated branch
or group tracking rule is available. Integrating an arbitrary array index
across changing mode counts does not define a modal conductance. Missing
or unresolved nodes, including a missing zero-node limit, must make any
affected modal integral explicitly incomplete.

## References

- Z.-Y. Ong and G. Zhang, *Physical Review B* **91**, 174302 (2015),
  [doi:10.1103/PhysRevB.91.174302](https://doi.org/10.1103/PhysRevB.91.174302),
  with [erratum **93**, 019901 (2016)](https://doi.org/10.1103/PhysRevB.93.019901).
  This introduced the Bloch-matrix extension; the later formulations below
  supply the practical normalization and scattering conventions.
- Z.-Y. Ong, *Journal of Applied Physics* **124**, 151101 (2018),
  [doi:10.1063/1.5048234](https://doi.org/10.1063/1.5048234),
  [author preprint](https://arxiv.org/abs/1809.10894).
- Z.-Y. Ong, *Physical Review B* **98**, 195301 (2018),
  [doi:10.1103/PhysRevB.98.195301](https://doi.org/10.1103/PhysRevB.98.195301),
  [author preprint](https://arxiv.org/abs/1811.02732).
  This develops transmission, reflection and their flux-conservation tests.
- H. Boumrar, M. Hamidi, H. Zenia and S. Lounis,
  *Journal of Physics: Condensed Matter* **32**, 355302 (2020),
  [doi:10.1088/1361-648X/ab88f5](https://doi.org/10.1088/1361-648X/ab88f5),
  [author preprint](https://arxiv.org/abs/1912.11506).
  This treats generalized Fisher-Lee normalization for nonorthogonal modes.
- J. C. Klockner, J. C. Cuevas and F. Pauly, *Physical Review B* **97**,
  155432 (2018),
  [doi:10.1103/PhysRevB.97.155432](https://doi.org/10.1103/PhysRevB.97.155432),
  [author preprint](https://arxiv.org/abs/1801.10379).
  This distinguishes transmission eigenchannels and their central patterns.
