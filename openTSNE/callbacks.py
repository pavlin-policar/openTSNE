import logging

import numpy as np
from scipy.sparse import csr_matrix

from openTSNE import kl_divergence
from openTSNE.tsne import IterationState, TSNEEmbedding, kl_divergence_h2

log = logging.getLogger(__name__)


class Callback:
    def optimization_about_to_start(self):
        """This is called at the beginning of the optimization procedure."""

    def __call__(self, state: IterationState):
        """This is the main method called from the optimization.

        Parameters
        ----------
        state: IterationState
            Per-iteration snapshot containing the iteration number, the current
            embedding and gradient (both copies), the error, the current
            exaggeration factor, and the degrees-of-freedom value and gradient.
            See :class:`openTSNE.tsne.IterationState` for the full list of
            fields.

        Returns
        -------
        stop_optimization: bool
            If this value is set to ``True``, the optimization will be
            interrupted.

        """


class VerifyExaggerationError(Callback):
    """Used to verify that the exaggeration correction implemented in
    `gradient_descent` is correct."""

    def __init__(self, embedding: TSNEEmbedding) -> None:
        self.embedding = embedding
        # Keep a copy of the unexaggerated affinity matrix
        self.P = self.embedding.affinities.P.copy()

    def __call__(self, state: IterationState):
        # With the parameters of this run, and with the dof gradient where the run
        # has it: H2 may then sum in another way, within its tolerance
        true_error = state.objective(
            state.embedding, self.P, dof=state.dof, should_eval_error=True
        ).error
        if abs(true_error - state.error) > 1e-8:
            raise RuntimeError("Correction term is wrong.")
        else:
            log.info(
                "Corrected: %.4f - True %.4f [eps %.4f]"
                % (state.error, true_error, abs(true_error - state.error))
            )


class ErrorApproximations(Callback):
    """Check how good the error approximations are. Of course, we use an
    approximation for P so this itself is an approximation.

    The errors of methods that do not support the dimension of the embedding stay
    empty: interpolation has no 3-D embeddings, and H2 no 1-D ones."""

    def __init__(self, P: csr_matrix):
        self.P = P.copy()
        self.exact_errors = []
        self.bh_errors = []
        self.fft_errors = []
        self.h2_errors = []

    def __call__(self, state: IterationState):
        embedding = state.embedding
        exact_error = kl_divergence.kl_divergence_exact(
            self.P.toarray(), embedding, dof=state.dof
        )
        bh_error = kl_divergence.kl_divergence_approx_bh(
            self.P.indices, self.P.indptr, self.P.data, embedding, dof=state.dof
        )
        if embedding.shape[1] in (1, 2):
            fft_error = kl_divergence.kl_divergence_approx_fft(
                self.P.indices, self.P.indptr, self.P.data, embedding, dof=state.dof
            )
            self.fft_errors.append(fft_error)

        if embedding.shape[1] in (2, 3):
            h2_error = kl_divergence_h2(
                embedding, self.P, state.dof, {"tolerance": 1e-3}, should_eval_error=True
            ).error
            self.h2_errors.append(h2_error)

        self.exact_errors.append(exact_error)
        self.bh_errors.append(bh_error)

    def report(self):
        exact_errors = np.array(self.exact_errors)
        bh_errors = np.array(self.bh_errors)

        bh_diff = bh_errors - exact_errors
        print(
            "Barnes-Hut: mean difference %.4f (±%.4f)"
            % (np.mean(bh_diff), np.std(bh_diff))
        )

        if self.fft_errors:
            fft_diff = np.array(self.fft_errors) - exact_errors
            print(
                "Interpolation: mean difference %.4f (±%.4f)"
                % (np.mean(fft_diff), np.std(fft_diff))
            )

        if self.h2_errors:
            h2_diff = np.array(self.h2_errors) - exact_errors
            print("H2: mean difference %.4f (±%.4f)" % (np.mean(h2_diff), np.std(h2_diff)))
