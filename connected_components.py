import os
import cv2
import csv
from math import sqrt, prod
from glob import glob
os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = '1099511627776'

if __name__ == '__main__':

    all_slides = [['slide_id','high_attention_area','components','sdd']]
    root = '/nfs/rnas/projects/DeePCa/trainings/CLAM/train34_finalcohort_BRCA_GP/deploy/'
    heatmaps_path = root+'heatmaps/fold_4/heatmap_production_results'
    slides = glob(heatmaps_path+'/**/*bc_-1*.jpg')
    slides = [s for s in slides if '_instscore' not in s]
    l=len(slides)
    print(f'Processing {l} heatmaps...')
    for i,slide in enumerate(slides):
        img = cv2.imread(slide)
        gray_img = cv2.cvtColor(img , cv2.COLOR_BGR2GRAY)
        tissue_area = prod(gray_img[gray_img!=255].shape)
        
        # Applying threshold 
        threshold = cv2.threshold(gray_img, 200, 255, 0)[1]
        imagem = cv2.bitwise_not(threshold)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (100,100))
        imagem = cv2.morphologyEx(imagem, cv2.MORPH_OPEN, kernel)
        imagem = cv2.morphologyEx(imagem, cv2.MORPH_CLOSE, kernel)

        n_labels, ids_im, stats, centroids = cv2.connectedComponentsWithStats(imagem, 4, cv2.CV_32S)
        area = 100*stats[1:,cv2.CC_STAT_AREA].sum()/tissue_area
        n_labels -= 1
        centroids = centroids[1:]
        sdd = sqrt(((((centroids[:,0]-centroids[:,0].mean())**2).sum())/len(centroids))+
                ((((centroids[:,1]-centroids[:,1].mean())**2).sum())/len(centroids)))
        slide_id = slide.split('_0.5_roi')[0]
        slide_id = slide_id.split('/')[-1]

        all_slides.append([slide_id,str(area), str(n_labels),str(sdd)])
        print(f'Saving connected components image {i}/{l}: {slide_id}...')
        output = ids_im.astype("uint8") * 255
        os.makedirs(root+'connected_components/', exist_ok=True)
        cv2.imwrite(root+'connected_components/'+slide_id+'.jpg', output)

    print('Saving output CSV...')
    with open(root+'connected_components.csv', 'w+') as f:
        writer = csv.writer(f)
        writer.writerows(all_slides)
