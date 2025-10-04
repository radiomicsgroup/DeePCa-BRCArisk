import pandas as pd
import argparse
import numpy as np
import h5py
import openslide as ops
from math import sqrt
from tqdm import tqdm
from scipy.stats import percentileofscore
from scipy.spatial import cKDTree
from utils.eval_utils import initiate_model
from pathlib import Path
import torch
import torch.nn.functional as F

device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

def distance(p0, p1):
    return sqrt((p0[0] - p1[0])**2 + (p0[1] - p1[1])**2)

def getFeaturesAttention(mycsv,info,slides_info,feats_dir,ckpt_path,emb_dim,target_label, output):
    ### Load CSV files and create an array of cell areas and cell positions
    print('')
    print('     ... loading file {} and stacking cell sizes and cell positions ...'.format(mycsv))
    df = pd.read_csv(mycsv)
    Wpos_array = df['Centroid X µm']
    Hpos_array = df['Centroid Y µm']
    df = df[[c for c in df.columns if 'Nucleus' in c]]
    cell_coords = [(x,y) for x,y in zip(Wpos_array,Hpos_array)]

    slide_name=str(Path(mycsv).stem)
    ## Load CSV of target label
    df_info = pd.read_csv(info)
    label = df_info.loc[df_info.slide_id==slide_name, target_label].item()
    label = torch.tensor(label).to(device)
    slide_path = df_info.loc[df_info.slide_id==slide_name, 'slide_path'].iloc[0]
    del df_info

    ## Load features-coord pairs
    feats_path = (Path(feats_dir) / (slide_name+'.h5'))
    file = h5py.File(feats_path, 'r')
    feats = torch.tensor(file['feats'][:]).to(device).to(torch.float32)
    coords = file['coords'][:]
    file.close()

    ## Get coords of the centre of the tiles
    wsi = ops.open_slide(slide_path)
    pxum_x = float(wsi.properties['openslide.mpp-x'])
    pxum_y = float(wsi.properties['openslide.mpp-y'])
    tile_size_y = min([abs(coords[0][0]-coords[i][0]) for i in range(1,len(coords)) if coords[0][0]!=coords[i][0]])
    tile_size_x = min([abs(coords[0][1]-coords[i][1]) for i in range(1,len(coords)) if coords[0][1]!=coords[i][1]])
    centre_coords = [((c[0]+tile_size_x/2)*pxum_x,(c[1]+tile_size_y/2)*pxum_y) for c in coords]

    ksample = 150 if int(len(centre_coords)/2)>150 else int(len(centre_coords)/2)
    ## Get tiles' class after clustering layer
    model_args=argparse.Namespace(**{"model_type": "clam_sb",
                                    "initiate_fn": "initiate_model",
                                    "model_size": "small",
                                    "drop_out": 0.,
                                    "embed_dim": emb_dim,
                                    "n_classes": 2,
                                    "k_sample": ksample})
    model =  initiate_model(model_args, ckpt_path, device)
    _, Y_prob, _, A, instance_results = model(feats, label=label, instance_eval=True, return_features=True)
    ## Compute percentile of scores
    out_base = Path(output) / Path("slide_rep")
    out_base.mkdir(parents=True, exist_ok=True)
    with h5py.File((out_base / Path(slide_path).name).with_suffix('.h5'), "w") as f:
        f["rep"] = instance_results["features"].detach().cpu().numpy().flatten()
        f["Y_prob"] = Y_prob.detach().cpu().numpy()
    scores = A.detach().cpu().numpy().flatten()
    scores = np.array([percentileofscore(scores, scores[i]) for i in tqdm(range(len(scores)))])
    tiles_class = instance_results["inst_preds"]
    tiles_logits = instance_results["inst_logits"]
    ## Get top 150 tiles for both classes
    A = F.softmax(A, dim=1)
    top_p_ids = torch.topk(A, k=ksample)[1][-1]
    top_n_ids = torch.topk(-A, k=ksample)[1][-1]
    top_instances = torch.cat([top_p_ids, top_n_ids], dim=0)
    
    ## Assing cells to each tile
    tree = cKDTree(centre_coords)
    _, cells_n = tree.query(cell_coords)
    
    ## Compute tile mean features
    df["tile"] = cells_n
    grouped_cells = df.groupby("tile")
    cells_per_tile = grouped_cells.size().values
    mean_features = grouped_cells.mean()
    mean_features["n_cells"] = cells_per_tile
    mean_features = mean_features.reindex(list(range(scores.size)),fill_value=0) ## Add rows of empty tiles filled with zeros
    mean_features["coords_X"] = coords[:,0]
    mean_features["coords_Y"] = coords[:,1]
    mean_features["attention"] = scores

    mean_features_tops = mean_features.iloc[top_instances.cpu(),:]
    mean_features_tops["tile_class"] = tiles_class
    mean_features_tops["tile_logit_0"] = tiles_logits[:,0]
    mean_features_tops["tile_logit_1"] = tiles_logits[:,1]

    ## Save CSVs
    out_base = Path(output) / Path("tiles")
    out_base.mkdir(parents=True, exist_ok=True)
    mean_features.to_csv((out_base / Path(slide_path).name).with_suffix('.csv'))

    out_base = Path(output) / Path("top_tiles")
    out_base.mkdir(parents=True, exist_ok=True)
    mean_features_tops.to_csv((out_base / Path(slide_path).name).with_suffix('.csv'))

	
if __name__ == "__main__":
	
    ### Print help and parse arguments
    parser = argparse.ArgumentParser(description='Compare morphology features in high/low attention tiles')
    parser.add_argument('csv_file', help='path to CSV file storing the cell segmentation information. This code expect a CSV file containing the following columns: -- columns with variable name "Nucleus: *", where different nucleus measurements from all detected cells are reported, -- columns with variable names "Centroid X µm" and "Centroid Y µm", storing the position of cells (in um) along the X (horizontal, i.e. image width) and Y (vertical, i.e. image height) direction')
    parser.add_argument('info_file', help='path to CSV containing slides id and target labels.')
    parser.add_argument('slide_file', help='path to CSV containing locations of original slides.')
    parser.add_argument('feats_dir', help='directory where all featues .h5 files are stored.')
    parser.add_argument('chkp', help='model checkpoint for which attentions have been calculated.')
    parser.add_argument('emb_dim', help='dimensions of the model embeddings')
    parser.add_argument('output', help='directory to save CSVs. Inside the given directory, the folder "tiles" and "top_tiles" will be created to save the respectives CSVs.')
    parser.add_argument('--target_label', default='BRCA', help='target label. Default: BRCA.')
	
    args=parser.parse_args()
    csv = args.csv_file
    info = args.info_file
    feats_dir = args.feats_dir
    model_ckp = args.chkp
    emb_dim = int(args.emb_dim)
    slides_info = args.slide_file
    out = args.output
    target = args.target_label

    getFeaturesAttention(csv,info,slides_info,feats_dir,model_ckp,emb_dim,target, out)
	