.. intro_start

.. image:: docs/logos/scikit-activeml-logo.png
   :class: dark-light
   :align: center
   :width: 40%
   :alt: scikit-activeml

|

==========================================================================
A Comprehensive and User-Friendly Active Learning Library
==========================================================================
|Doc| |Codecov| |PythonVersion| |PyPi| |Downloads| |Paper|

.. |Doc| image:: https://img.shields.io/badge/docs-latest-green
   :target: https://scikit-activeml.github.io/latest/

.. |Codecov| image:: https://codecov.io/gh/scikit-activeml/scikit-activeml/branch/master/graph/badge.svg
   :target: https://app.codecov.io/gh/scikit-activeml/scikit-activeml

.. |PythonVersion| image:: https://img.shields.io/pypi/pyversions/scikit-activeml.svg
   :target: https://pypi.org/project/scikit-activeml/

.. |PyPi| image:: https://badge.fury.io/py/scikit-activeml.svg
   :target: https://pypi.org/project/scikit-activeml/

.. |Paper| image:: https://img.shields.io/badge/paper-JMLR-blue.svg
   :target: https://jmlr.org/papers/v27/25-1999.html

.. |Downloads| image:: https://static.pepy.tech/badge/scikit-activeml
   :target: https://www.pepy.tech/projects/scikit-activeml

**scikit-activeml** is a Python library for active learning. Labeling data is
often difficult, time-consuming, or expensive. Active learning aims to reduce
labeling effort by selecting informative samples for annotation.
The library builds on `scikit-learn <https://scikit-learn.org/stable/>`_ and
supports deep learning with PyTorch via
`skorch <https://skorch.readthedocs.io/en/stable/>`__.

- **Over 60 query strategies** for pool-based and stream-based active
  learning, from uncertainty sampling to BADGE.
- **Many learning settings**: classification and regression, multi-label
  classification, and classification with labels from multiple annotators.
- **scikit-learn interface**: use scikit-learn classifiers and regressors,
  and mark unlabeled samples as missing labels in ``y``.
- **Deep active learning**: train PyTorch modules via skorch and query with
  their learned embeddings.
- **Peer-reviewed**: published in the Journal of Machine Learning Research.

To learn the basic cycle, read the
`Concepts <https://scikit-activeml.github.io/latest/concepts.html>`_ page and
the tutorial
`Pool-based Active Learning: Getting Started <https://scikit-activeml.github.io/latest/generated/tutorials/00_pool_getting_started.html>`_.
The animations below show pool-based and stream-based active learning on
real data, together with the code that produces them:


.. list-table::
   :widths: 50 50
   :header-rows: 0

   * - .. image:: docs/logos/readme_pool.gif
          :width: 100%
          :alt: Pool-based active learning with BADGE on Reuters news: the
                labeled samples in a t-SNE plot and the learning curve
     - .. image:: docs/logos/readme_stream.gif
          :width: 100%
          :alt: Stream-based active learning with Split on CIFAR-10 images:
                the labeled samples in a t-SNE plot, the share of labels,
                and the learning curve

.. raw:: html

   <div style="clear: both;"></div>

.. code_snippets_start

.. raw:: html

   <details>
   <summary style="font-size: 100%; font-weight: bold;">
      <b>🏊 Pool-based Active Learning: Code Snippet</b>
   </summary>

The following snippet implements an active learning cycle with 15
iterations using a PyTorch-based classifier (wrapped via
:code:`SkorchClassifier`) and the BADGE query strategy on
sentence-transformer embeddings of the Reuters-21578 dataset obtained
from the pretrained SentenceTransformer model `all-MiniLM-L6-v2`.
Unlabeled data is represented by the value :code:`missing_label` in the
label vector :code:`y_train`. Note that the packages `torch <https://pytorch.org/>`_,
`sentence_transformers <https://www.sbert.net/>`_, and `datasets
<https://huggingface.co/docs/datasets/en/quickstart>`_ are not included in the
default scikit-activeml installation and must be installed separately. You
can do this via:

.. code-block:: bash

   pip install -U torch torchvision
   pip install -U 'scikit-activeml[opt]' datasets sentence-transformers

Note that you might need to adjust this command for GPU support with
PyTorch.

.. code-block:: python

   import numpy as np
   import torch
   from torch import nn
   from torch.optim.lr_scheduler import CosineAnnealingLR
   from datasets import load_dataset
   from sentence_transformers import SentenceTransformer
   from skorch.callbacks import LRScheduler

   from skactiveml.classifier import SkorchClassifier
   from skactiveml.pool import Badge

   # Define the device depending on its availability.
   device = "cuda" if torch.cuda.is_available() else "cpu"

   # Seed the initialization and training of the network.
   torch.manual_seed(0)

   # Load data from Huggingface and encode it via `sentence_transformers`.
   ds_train = load_dataset("yangwang825/reuters-21578", split="train")
   ds_test = load_dataset("yangwang825/reuters-21578", split="test")
   mdl = SentenceTransformer("all-MiniLM-L6-v2", device=device)
   X_pool = mdl.encode(ds_train["text"], show_progress_bar=True)
   y_pool = np.asarray(ds_train["label"], dtype=np.int64)
   X_test = mdl.encode(ds_test["text"], show_progress_bar=True)
   y_test = np.asarray(ds_test["label"], dtype=np.int64)
   n_features, classes = X_pool.shape[1], np.unique(y_pool)
   missing_label = -1

   # Build your `torch` module for classification, which outputs:
   # - classification logits,
   # - learned sample embeddings.
   class ClassificationModule(nn.Module):
       def __init__(self, n_features, n_classes, n_hidden_units):
           super().__init__()
           self.linear_1 = nn.Linear(n_features, n_hidden_units)
           self.linear_2 = nn.Linear(n_hidden_units, n_classes)
           self.activation = nn.ReLU()

       def forward(self, x):
           x_embed = self.linear_1(x)
           logits = self.linear_2(self.activation(x_embed))
           return logits, x_embed

   # Wrap your torch module via a `skactiveml` wrapper, which requires the
   # definition of training parameters.
   clf = SkorchClassifier(
       module=ClassificationModule,
       criterion=nn.CrossEntropyLoss,
       # Each mapping entry is interpreted as:
       #   name -> (idx in module.forward, post-hoc transform).
       forward_outputs={"proba": (0, nn.Softmax(dim=-1)), "emb": (1, None)},
       # Set `skorch`-specific parameters. Double underscore can be used to set
       # nested parameters, i.e., `module__n_features` sets `n_features` of
       # `module` (see `skorch` documentation for more details).
       neural_net_param_dict={
           # Module-related parameters.
           "module__n_features": n_features,
           "module__n_hidden_units": 128,
           "module__n_classes": len(classes),
           # Optimizer-related parameters.
           "max_epochs": 100,
           "batch_size": 16,
           "lr": 0.01,
           "optimizer": torch.optim.RAdam,
           "callbacks": [
               ("lr_scheduler", LRScheduler(policy=CosineAnnealingLR, T_max=100))
           ],
           # General parameters.
           "verbose": 0,
           "device": device,
           "train_split": False,
           "iterator_train__shuffle": True,
       },
       classes=classes,
       missing_label=missing_label,
   ).initialize()

   # Start the active learning cycle with zero initial labels.
   y_train = np.full_like(y_pool, missing_label)

   # Create query strategy such that:
   #   P_class, X_embed = clf.predict_proba(X, **clf_embedding_flag_name).
   qs = Badge(
       missing_label=missing_label,
       clf_embedding_flag_name={"extra_outputs": "emb"},
       random_state=0,
   )

   # Define the active learning parameters.
   n_cycles = 15
   batch_size = 4

   # Execute active learning cycles.
   for c in range(n_cycles):
       # Since we train the classifier outside of `qs.query` in this example,
       # we use `fit_clf=False` to avoid unnecessary retraining during
       # querying.
       query_idx = qs.query(
           X=X_pool,
           y=y_train,
           batch_size=batch_size,
           clf=clf,
           fit_clf=False,
       )
       y_train[query_idx] = y_pool[query_idx]
       clf.fit(X_pool, y_train)

   print(f"Final accuracy: {clf.score(X_test, y_test)}")

.. raw:: html

   </details>

.. raw:: html

   <details>
   <summary style="font-size: 100%; font-weight: bold;">
     <b>🌊 Stream-based Active Learning: Code Snippet</b>
   </summary>

The following snippet implements a stream-based active learning cycle over
300 time steps on CIFAR-10 embeddings computed with the pretrained DINOv2
vision transformer. A PyTorch-based classifier
(wrapped via :code:`SkorchClassifier`) is trained online, and the
Split query strategy is used with a labeling budget of 10%, which its
budget manager tracks over about the last 100 samples. Unlabeled data is represented by the value :code:`missing_label` in
the label vector :code:`y_train`. Note that the packages `torch <https://pytorch.org/>`_,
`transformers <https://huggingface.co/docs/transformers/en/quicktour>`_, and `datasets
<https://huggingface.co/docs/datasets/en/quickstart>`_ are not included in the
default scikit-activeml installation and must be installed separately.

.. code-block:: bash

   pip install -U torch torchvision
   pip install -U 'scikit-activeml[opt]' datasets transformers

Note that you might need to adjust this command for GPU support with
PyTorch.

.. code-block:: python

   import numpy as np
   import torch
   from torch import nn
   from torch.optim.lr_scheduler import CosineAnnealingLR
   from datasets import load_dataset
   from skorch.callbacks import LRScheduler
   from transformers import AutoImageProcessor, Dinov2Model

   from skactiveml.classifier import SkorchClassifier
   from skactiveml.stream import Split

   # Define the device depending on its availability.
   device = "cuda" if torch.cuda.is_available() else "cpu"

   # Seed the initialization and training of the network.
   torch.manual_seed(0)

   # Load data and embed the stream and test images.
   ds = load_dataset("cifar10")
   processor = AutoImageProcessor.from_pretrained(
       "facebook/dinov2-small", use_fast=True
   )
   model = Dinov2Model.from_pretrained("facebook/dinov2-small").to(device).eval()
   def embed(batch):
       inputs = processor(images=batch["img"], return_tensors="pt").to(device)
       with torch.no_grad():
           out = model(**inputs).last_hidden_state[:, 0]
       batch["emb"] = out.cpu().numpy()
       return batch
   ds_stream = ds["train"].select(range(300))
   ds_stream = ds_stream.map(embed, batched=True, batch_size=128)
   ds_test = ds["test"].map(embed, batched=True, batch_size=128)
   X_stream = np.stack(ds_stream["emb"], dtype=np.float32)
   y_stream = np.array(ds_stream["label"], dtype=np.int64)
   X_test = np.stack(ds_test["emb"], dtype=np.float32)
   y_test = np.array(ds_test["label"], dtype=np.int64)
   n_features, classes = X_stream.shape[1], np.unique(y_stream)
   missing_label = -1

   # Build `torch` module for classification, outputting classification logits.
   class ClassificationModule(nn.Module):
       def __init__(self, n_features, n_classes, n_hidden_units):
           super().__init__()
           self.linear_1 = nn.Linear(n_features, n_hidden_units)
           self.linear_2 = nn.Linear(n_hidden_units, n_classes)
           self.activation = nn.ReLU()

       def forward(self, x):
           x_embed = self.linear_1(x)
           logits = self.linear_2(self.activation(x_embed))
           return logits

   # Wrap your torch module via a `skactiveml` wrapper, which requires the
   # definition of training parameters.
   clf = SkorchClassifier(
       module=ClassificationModule,
       criterion=nn.CrossEntropyLoss,
       # Set `skorch`-specific parameters. Double underscore can be used to set
       # nested parameters, i.e., `module__n_features` sets `n_features` of
       # `module` (see `skorch` documentation for more details).
       neural_net_param_dict={
           # Module-related parameters.
           "module__n_features": n_features,
           "module__n_hidden_units": 128,
           "module__n_classes": len(classes),
           # Optimizer-related parameters.
           "max_epochs": 100,
           "batch_size": 16,
           "lr": 0.01,
           "optimizer": torch.optim.RAdam,
           "callbacks": [
               ("lr_scheduler", LRScheduler(policy=CosineAnnealingLR, T_max=100))
           ],
           # General parameters.
           "verbose": 0,
           "device": device,
           "train_split": False,
           "iterator_train__shuffle": True,
       },
       classes=classes,
       missing_label=missing_label,
   ).initialize()

   # Start the stream with zero initial labels.
   y_train = np.full_like(y_stream, missing_label)

   # Execute active learning cycle.
   qs = Split(random_state=0, budget=0.1)
   n_cycles = len(X_stream)
   query_idx = []
   for t in range(n_cycles):
       # Since we train the classifier outside of `qs.query` in this example,
       # we use `fit_clf=False` to avoid unnecessary retraining during
       # querying.
       query_idx = qs.query(candidates=X_stream[[t]], clf=clf, fit_clf=False)
       qs.update(candidates=X_stream[[t]], queried_indices=query_idx)
       if len(query_idx) > 0:
           y_train[t] = y_stream[t]
           clf.fit(X_stream, y_train)

   print(f"Final accuracy: {clf.score(X_test, y_test)}")

.. raw:: html

   </details>

.. code_snippets_end

.. intro_end

.. user_installation_start

💾 User Installation
--------------------
We recommend installing scikit-activeml with the optional dependencies, which
include skorch for **deep active learning** as well as River and CapyMOA for
**stream-based active learning**:

.. code-block:: bash

   pip install -U 'scikit-activeml[opt]'

The deep learning support expects PyTorch in your environment. Since the
right PyTorch build depends on your hardware and CUDA setup, scikit-activeml
does **not** install PyTorch. Install it by following the
`PyTorch instructions of skorch <https://github.com/skorch-dev/skorch?tab=readme-ov-file#pytorch>`__.
CapyMOA needs a Java runtime, but only if you use its classifiers.
Version constraints are kept flexible so that scikit-activeml fits into
existing environments.

.. raw:: html

   <details>
   <summary style="font-size: 100%; font-weight: bold;">
     <b>Minimal Installation</b>
   </summary>
   The minimum way to install scikit-activeml is using:

.. code-block:: bash

  pip install -U scikit-activeml

This installs only the minimum requirements to avoid potential package
downgrades within your existing environment.

.. raw:: html

   </details>

.. raw:: html

   <details>
   <summary style="font-size: 100%; font-weight: bold;">
     <b>Tested Fallback Installation</b>
   </summary>
   If you prefer a configuration where dependency versions have been tested
   explicitly for this release, you can install scikit-activeml with the
   maximum tested core and optional requirements:

.. code-block:: bash

   pip install -U 'scikit-activeml[max,opt_max]'

This setup uses the versions listed in ``requirements_max.txt`` and
``requirements_opt_max.txt``, the newest versions tested for this release.
You can also install only the maximum tested core dependencies via:

.. code-block:: bash

   pip install -U 'scikit-activeml[max]'

.. raw:: html

   </details>

.. user_installation_end

.. quickstart_start

🚀 Quickstart
-------------
The following snippet needs only the minimal installation and runs in a few
seconds. Starting from 10 random labels on the digits dataset, BADGE selects
5 samples per cycle, and a logistic regression is retrained on the labels
acquired so far.

.. code-block:: python

   import numpy as np
   from sklearn.datasets import load_digits
   from sklearn.linear_model import LogisticRegression
   from sklearn.model_selection import train_test_split

   from skactiveml.classifier import SklearnClassifier
   from skactiveml.pool import Badge
   from skactiveml.utils import MISSING_LABEL, is_labeled

   X, y_true = load_digits(return_X_y=True)
   X_pool, X_test, y_pool, y_test = train_test_split(X, y_true, random_state=0)

   # Start with 10 random labels. `MISSING_LABEL` marks unlabeled samples.
   rng = np.random.default_rng(0)
   y = np.full(len(y_pool), MISSING_LABEL)
   init_idx = rng.choice(len(y_pool), size=10, replace=False)
   y[init_idx] = y_pool[init_idx]

   clf = SklearnClassifier(
       LogisticRegression(max_iter=1000), classes=np.unique(y_true)
   )
   qs = Badge(random_state=0)

   clf.fit(X_pool, y)
   for cycle in range(18):
       query_idx = qs.query(X=X_pool, y=y, clf=clf, fit_clf=False, batch_size=5)
       y[query_idx] = y_pool[query_idx]  # Replace with your labeling process.
       clf.fit(X_pool, y)

   accuracy = clf.score(X_test, y_test)
   print(f"Accuracy with {is_labeled(y).sum()} labels: {accuracy:.2f}")

.. quickstart_end

.. overview_start

🗂️ Query Strategy Overview
--------------------------
Use the `overview <https://scikit-activeml
.github.io/latest/generated/strategy_overview.html>`_ to find query strategies
for your learning setting. It filters strategies by the properties shown
below and provides paper references and
`visual examples <https://scikit-activeml.github.io/latest/generated/sphinx_gallery_examples/index.html>`_.

.. image:: docs/logos/query-strategy-properties.svg
   :alt: Query strategy properties: task, target type, annotation type, selection principle, and pool batching
   :class: dark-light
   :align: center
   :width: 100%

.. overview_end

.. examples_start

📚 In-depth Tutorials
---------------------

The table below summarizes a subset of our many in-depth `tutorials <https://scikit-activeml
.github.io/latest/tutorials.html>`_.
Each entry lists the active learning scenario, prediction task, data
modality, and models used in the tutorial.

.. list-table::
   :header-rows: 1
   :class: tutorial-summary-table stacked-table

   * - Tutorial
     - Scenario
     - Task
     - Data
     - Model
   * - `Deep Active Learning by Fine-tuning DINOv2 <https://scikit-activeml.github.io/latest/generated/tutorials/01_deep_pool_al_with_skorch.html>`_
     - Pool
     - Classification
     - Image
     - - DINOv2 with a trainable backbone and classification head
   * - `Pool-based Multi-label Active Learning: Getting Started <https://scikit-activeml.github.io/latest/generated/tutorials/30_pool_multilabel_getting_started.html>`_
     - Pool
     - Classification
     - Audio
     - - Perch v2 embeddings and an MLP
   * - `Advanced Pool-based Active Learning for Regression <https://scikit-activeml.github.io/latest/generated/tutorials/07_pool_advanced_regression.html>`_
     - Pool
     - Regression
     - Tabular
     - - Gradient-boosted trees (XGBoost)
       - MLP
       - Random forest
   * - `Stream-based Active Learning with scikit-learn, River, and CapyMOA <https://scikit-activeml.github.io/latest/generated/tutorials/20_stream_getting_started.html>`_
     - Stream
     - Classification
     - Text
     - - SentenceTransformer embeddings with scikit-learn, River, and CapyMOA classifiers

.. examples_end

.. contributing_start

🤝 Contributing
---------------
Contributions are welcome, from bug reports to new query strategies. The
`contributing guide <https://scikit-activeml.github.io/latest/contributing.html>`_
explains how to set up a development environment, add a query strategy, and
open a pull request. Ask questions in
`GitHub Discussions <https://github.com/scikit-activeml/scikit-activeml/discussions>`_
and report bugs in
`GitHub Issues <https://github.com/scikit-activeml/scikit-activeml/issues>`_.

.. contributing_end

.. citing_start

📝 Citing
---------
If you use scikit-activeml in your research or projects, please cite the
following work and consider starring the repository to help others discover it:

.. code-block:: bibtex

    @article{JMLR:v27:25-1999,
        author={Herde, Marek and Pham, Minh Tuan and Kottke, Daniel and Benz, Alexander and L{\"u}hrs, Lukas and Mergard, Pascal and Sandrock, Christoph and Cheng, Jiaying and Roghman, Atal and M{\"u}jde, Mehmet and Rauch, Lukas and Sick, Bernhard},
        title={{scikit-activeml: A Comprehensive and User-Friendly Active Learning Library}},
        journal={Journal of Machine Learning Research},
        year={2026},
        volume={27},
        number={184},
        pages={1--20},
        url={https://jmlr.org/papers/v27/25-1999.html}
    }

Where available, please also cite the original research articles for any
query strategies, classifiers, regressors, or other methods you use from
``skactiveml``. The relevant references are listed in the corresponding API
documentation.

.. citing_end

.. license_start

⚖️ License
----------
``scikit-activeml`` is primarily licensed under the `BSD 3-Clause License
<https://github.com/scikit-activeml/scikit-activeml/blob/master/LICENSE.txt>`__.
Incorporated third-party code retains its respective licenses:

- Parts of ``BatchBALD``, ``GreedyBALD``, and ``batch_bald`` are modifications
  of `batchbald_redux <https://github.com/BlackHC/batchbald_redux>`__
  (Apache-2.0).
- Parts of ``CostEmbeddingAL`` are modifications of
  `libact <https://github.com/ntucllab/libact>`__ (BSD-2-Clause) and
  `scikit-learn <https://github.com/scikit-learn/scikit-learn>`__
  (BSD-3-Clause).
- Parts of ``EpistemicUncertaintySampling`` are modifications of
  `scikit-learn <https://github.com/scikit-learn/scikit-learn>`__
  (BSD-3-Clause).

The full license texts and notices can be found in the `LICENSES directory
<https://github.com/scikit-activeml/scikit-activeml/tree/master/LICENSES>`__
and are distributed with the source package and wheel. 

.. license_end
