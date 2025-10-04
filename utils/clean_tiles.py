import argparse
from glob import glob
from wsi_tile_cleanup import filters, utils
import os, shutil
import multiprocessing as mp


def get_artifacts(tile):
    
    vi_tile = utils.read_image(tile)
    bands = utils.split_rgb(vi_tile)

    artifacts={}
    # pen marks
    colors = ["red", "green", "blue"]
    for color in colors:
        perc = filters.pen_percent(bands, color)
        if perc>=0.1:
            artifacts.update({color: perc})
    # black artifacts
    perc = filters.blackish_percent(bands)
    if perc>=0.1:
        artifacts.update({'blackish': perc})

    if artifacts:
        return (tile, artifacts)

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Remove tiles with pen marks and black artifacts')
    parser.add_argument('input', help='Path to folder containing tiles')
    parser.add_argument('--output', help='Set path to save excluded tiles. If not set, excluded tiles will just be removed from the input directory (default)')
    parser.add_argument('--nt', default=-1, help='Number of threads for parallel processing. -1 means all available (default)')
    parser.add_argument('--verbose', default=0, help='Print excluded tiles and their artifact percentaje')
    args=parser.parse_args()
    
    if args.output is None: args.output = args.input
    threads = mp.cpu_count() if args.nt == -1 else int(args.nt)

    just_remove = (args.input == args.output)

    tiles = list(glob(args.input+'**/*.jpg', recursive=True))
    
    with mp.Pool(processes=threads) as pool:
        excluded_tiles = pool.map(get_artifacts, tiles)
    excluded_tiles = [t for t in excluded_tiles if t is not None]

    if not just_remove:
        os.makedirs(args.output, exist_ok=True)
    
    ## print excluded tiles
    for tile, artifacts in excluded_tiles:
        if just_remove:
            os.remove(tile)
        else:
            shutil.move(tile, args.output)
        if args.verbose:
            print(f"Excluded tile {tile.split('/')[-1]}")
            for artifact, perc in artifacts.items():
                print(f"    {artifact}: {perc*100:.2f} %")
    print(f'Excluded {len(excluded_tiles)}/{len(tiles)} tiles')
