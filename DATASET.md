## Dataset

The overall directory structure should be:
```
│PointScol/
├──5class/              # Raw point cloud data
├──5class_test/         # Processed data for model
├──cfgs/
├──datasets/
├──.......
```

### 5-Class Scoliosis Dataset (Custom)

Due to patient privacy and institutional review board requirements, the raw 3D imaging data and clinical records are not publicly available; data requests should be directed to the corresponding author (J.L.Y.). The structure below documents the expected data format.

#### Raw Data Structure (`5class/`)
The raw point cloud files (txt format) should be stored in subdirectories named after their class labels.

```
│5class/
├──0-10/
│  ├── 000001.txt
│  ├── ...
├──11-20/
│  ├── 000002.txt
│  ├── ...
├──21-30/
├──31-40/
├──40+/
```

#### Processed Data Structure (`5class_test/`)
The processed data required by the model is stored here. Note that it follows the ModelNet file naming convention.

```
│5class_test/
├── modelnet40_shape_names.txt       # Contains class names: 0-10, 11-20, 21-30, 31-40, 40+
├── modelnet40_train.txt             # List of training samples
├── modelnet40_test.txt              # List of testing samples
├── modelnet5_test_10000pts_fps.dat  # Processed point cloud data file
```