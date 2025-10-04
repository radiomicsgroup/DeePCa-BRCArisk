import qupath.lib.gui.tools.MeasurementExporter
import qupath.lib.objects.PathCellObject

def im_name = GeneralTools.getNameWithoutExtension(getCurrentServer().getMetadata().getName())
def cal = getCurrentServer().getPixelCalibration()
double pW = cal.getPixelWidthMicrons()
double pH = cal.getPixelHeightMicrons()
double rpx = (pW+pH)/2

setColorDeconvolutionStains('{"Name" : "H-DAB adjusted", "Stain 1" : "Hematoxylin", "Values 1" : "0.725 0.657 0.206 ", "Stain 2" : "Eosin", "Values 2" : "0.312 0.788 0.531 ", "Background" : " 255 255 255 "}')
selectObjects(getAnnotationObjects().findAll({it.getDisplayedName().contains("Annotation")}))
runPlugin('qupath.imagej.detect.cells.WatershedCellDetection', '{"detectionImageBrightfield": "Hematoxylin OD", "requestedPixelSizeMicrons": '+rpx+', "backgroundRadiusMicrons": 8.0, "medianRadiusMicrons": 0.0, "sigmaMicrons": 1.5, "minAreaMicrons": 10.0, "maxAreaMicrons": 100.0, "threshold": 0.1, "maxBackground": 2.0, "watershedPostProcess": true, "cellExpansionMicrons": 5.0, "includeNuclei": true, "smoothBoundaries": true, "makeMeasurements": true}');

getProjectEntry().saveImageData(getCurrentImageData())
fireHierarchyUpdate()

entryList = []
entryList << getProjectEntry()
def exporter = new MeasurementExporter()
                   .imageList(entryList)
                   .separator(",")
                   .exportType(PathCellObject.class)
                   .exportMeasurements(new File('/nfs/rnas/projects/DeePCa/QP_features/PROREPAIR_tumorROIs/'+im_name+'.csv'))
