.. _data-loading:

Loading your Data
==================

``fusilli`` facilitates fusion of **tabular data with tabular data** (two or three modalities) or **tabular data with images**.

Data Format Requirements
----------------------------

Your data must adhere to specific formats for ``fusilli`` to read it correctly with the :func:`fusilli.data.prepare_fusion_data` function.

The paths to the data source files must be in a dictionary before being passed to the :func:`fusilli.data.prepare_fusion_data` function.

.. code-block:: python

    data_paths = {
        "tabular1": "path/to/tabular1_data.csv",
        "tabular2": "path/to/tabular2_data.csv",
        "tabular3": "path/to/tabular3_data.csv",
        "image": "path/to/image_data.pt",
    }

.. warning::

    If you are not using a particular data source, set the value to ``""``.

    For example, if you are not using ``tabular2``, set ``tabular2`` in the dictionary to ``""``.

.. note::

    ``tabular3`` is optional. Most tabular-tabular fusion methods support a third tabular modality, but not all of
    them do, and it isn't supported for tabular-image fusion. See :ref:`choosing-a-model` for how to filter for
    models that support three tabular modalities.

Tabular and Tabular Data
~~~~~~~~~~~~~~~~~~~~~~~~~~

All tabular data must be in CSV format.

Columns named ``ID`` and ``prediction_label`` are required:

- ``ID``: Unique identifiers for each row.
- ``prediction_label``: Labels (integers for classification or floats for regression).


**Example of loading two tabular modalities:**

.. code-block:: python

    from fusilli.data import prepare_fusion_data

    data_paths = {
        "tabular1": "path/to/tabular1_data.csv",
        "tabular2": "path/to/tabular2_data.csv",
        "image": "",
    }

    data_module = prepare_fusion_data(prediction_task=...,
                                      fusion_model=some_example_model,
                                      data_paths=data_paths,
                                      output_paths=...)

**Example of loading three tabular modalities:**

Most tabular-tabular fusion methods also accept a third tabular modality. Just add a ``tabular3`` key with
the same CSV format (``ID`` and ``prediction_label`` columns) as the other tabular sources.

.. code-block:: python

    from fusilli.data import prepare_fusion_data

    data_paths = {
        "tabular1": "path/to/tabular1_data.csv",
        "tabular2": "path/to/tabular2_data.csv",
        "tabular3": "path/to/tabular3_data.csv",
        "image": "",
    }

    data_module = prepare_fusion_data(prediction_task=...,
                                      fusion_model=some_example_model_with_3_modalities,
                                      data_paths=data_paths,
                                      output_paths=...)

Using Functional Connectivity Data
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Functional connectivity matrices derived from fMRI can be used
as tabular inputs to fusilli by extracting the upper triangular
elements of each symmetric connectivity matrix (excluding the
diagonal). For example:

.. code-block:: python

    import numpy as np

    connectivity = np.load("connectivity.npy")
    features = connectivity[np.triu_indices_from(connectivity, k=1)]

This produces 4,950 features for a connectivity matrix containing
100 brain regions. Features should be organised into a CSV file
following the tabular data format described above, including
the required ID and prediction_label columns.

Given the potentially high dimensionality, feature scaling
(e.g., standardisation) is recommended, with parameters estimated
using training data only to avoid data leakage.

Alternatively, connectivity matrices can be treated as 2D images,
although convolutional architectures may not appropriately
represent their network structure. Fusilli's existing GNNs
operate on population-level graphs connecting subjects, rather
than brain-level graphs connecting regions.

Tabular and Image Data
~~~~~~~~~~~~~~~~~~~~~~~

Tabular data should follow the format specified above. Image data should be in a ``.pt`` file format with dimensions
``(num_samples, num_channels, height, width)``.

For example, for 100 2D 28x28 grey-scale images, my images.pt file would have the dimensions ``(100, 1, 28, 28)`` when I use ``torch.load()``.

For 100 3D 32x32x32 RGB images, my images.pt file would have the dimensions ``(100, 3, 32, 32, 32)`` when I use ``torch.load()``.

**Example of loading tabular and image data:**

.. code-block:: python

    from fusilli.data import prepare_fusion_data

    data_paths = {
        "tabular1": "path/to/tabular1_data.csv",
        "tabular2": "",
        "image": "path/to/image_data.pt",
    }

    data_module = prepare_fusion_data(prediction_task=...,
                                      fusion_model=some_example_model,
                                      data_paths=data_paths,
                                      output_paths=...)

Using NIfTI Data
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Imaging data in NIfTI format (.nii or .nii.gz) can be
converted into PyTorch tensors for use with fusilli using
the ``nibabel`` and ``torch`` libraries.

The following example converts multiple 3D NIfTI images
into a single .pt file:

.. code-block:: python

    import nibabel as nib
    import numpy as np
    import torch

    # List of NIfTI files, ordered to match the tabular data
    nifti_files = [
        "subject01.nii.gz",
        "subject02.nii.gz",
        "subject03.nii.gz",
    ]

    images = []

    for f in nifti_files:
        # Load NIfTI image
        data = nib.load(f).get_fdata(dtype=np.float32)

        # Check that the image is 3D
        if data.ndim != 3:
            raise ValueError(f"Expected 3D image: {f}")

        # Convert to tensor and add channel dimension
        images.append(torch.from_numpy(data).unsqueeze(0))

    # Stack subjects and save
    image_tensor = torch.stack(images)
    torch.save(image_tensor, "images.pt")

    print(image_tensor.shape)

The resulting tensor has dimensions
``(num_samples, num_channels, depth, height, width)``.
For example, three 128 x 128 x 128 images produce a tensor
of shape ``(3, 1, 128, 128, 128)``.

All images must have matching dimensions and should be
appropriately preprocessed (e.g., spatially aligned and
intensity normalised) before conversion. NB It is essential
to ensure that the order of images corresponds to the 
subject order in the accompanying tabular data.

Note that spatial metadata, including NIfTI affine
transformations, are not preserved in the resulting tensor.

Downsampling Images
*********************

To downsample images before model input, use the ``image_downsample_size`` parameter in the :func:`fusilli.data.prepare_fusion_data` function.

**Example of downsampling 2D images to 16x16:**

.. code-block:: python


    data_module = prepare_fusion_data(prediction_task=...,
                                      fusion_model=some_example_model,
                                      data_paths=data_paths,
                                      output_paths=...,
                                      image_downsample_size=(16, 16))

Applying Image Transforms
*********************************

To apply data augmentation or preprocessing transforms to your images, use the ``transforms`` parameter in the
:func:`fusilli.data.prepare_fusion_data` function. Pass a list of ``torchio.transforms`` functions with their
arguments already filled in - each one is applied to every image in turn. (For 2D images, ``fusilli`` handles adding
and removing the extra depth dimension that ``torchio`` expects internally, so you don't need to worry about that
yourself.)

**Example of applying a random flip and a random affine transform:**

.. code-block:: python

    import torchio.transforms as T

    my_transforms = [
        T.RandomFlip(axes=(0,), flip_probability=0.5),
        T.RandomAffine(degrees=10),
    ]

    data_module = prepare_fusion_data(prediction_task=...,
                                      fusion_model=some_example_model,
                                      data_paths=data_paths,
                                      output_paths=...,
                                      transforms=my_transforms)


-----

Incorporating External Test Data
--------------------------------

For evaluating models with external test data:

- Provide paths to test data sources in another dictionary like ``data_paths`` with the same keys ``tabular1``, ``tabular2``, and ``image``.
- Use the same data format as the training data.

Calling the evaluation figures functions with the method ``from_new_data`` will evaluate the model on the external test data and plot the results.

**Example of training and evaluating a model with external test data:**

.. code-block:: python

    from fusilli.data import prepare_fusion_data
    from fusilli.train import train_and_save_models
    from fusilli.eval import RealsVsPreds

    data_paths = {
        "tabular1": "path/to/tabular1_data.csv",
        "tabular2": "path/to/tabular2_data.csv",
        "image": "path/to/image_data.pt",
    }

    external_test_data_paths = {
        "tabular1": "path/to/tabular1_test_data.csv",
        "tabular2": "path/to/tabular2_test_data.csv",
        "image": "path/to/image_test_data.pt",
    }

    # Using the training data
    data_module = prepare_fusion_data(prediction_task=...,
                                      fusion_model=some_example_model,
                                      data_paths=data_paths,
                                      output_paths=...)

    # Train the model on the training data
    trained_model= train_and_save_models(data_module=data_module,
                                        fusion_model=some_example_model)

    # Evaluate the model on the external test data
    RealsVsPreds.from_new_data(trained_model, output_paths=..., test_data_paths=external_test_data_paths)

