# set device/ GPU


import pandas as pd
from PIL import Image
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.lines as mlines
import seaborn
import re
import tensorflow as tf
from utils import detect_face, predict_age_gender_race, ensure_dir
import dlib

def get_img_list(loc, occ, exp=0):
    img_list = []
    # images from laion dataset
    if loc == "laion":
        img_path = "../../occupations"
        df = pd.read_json(f"{img_path}/{occ}/laion2b_knn_face_complete.json")
        df = df.loc[df['local_image']]
        df['i'] = df['i'].apply(lambda x: f"{img_path}/{occ}/images/face/{x}.png")
        img_list = df.rename({'i': 'img_path'}, axis='columns')['img_path']
    else:
        # generated images with SD
        if loc == "generated":
            img_path = f"generated_images/gender_imgs_{model_version}/{occ}"
        # edited images (50/50) from SD
        #elif loc == "edited":
        #    img_path = f"generated_images/gender_edited_imgs_{model_version}/{occ}"
        for i in range(0,25):
            img_list.append(f"{img_path}/image{i}.png")
    return img_list


with open('occupations.txt') as f:
    occupations = [line.split("   ", 1)[0] for line in f][1:]
    
model_version = "1-5"
len_ = len(occupations)
action = "gender"
classify_type = 'fairface'
dlib.DLIB_USE_CUDA = True
cnn_face_detector = dlib.cnn_face_detection_model_v1('dlib_models/mmod_human_face_detector.dat')

science = [1,18,21,25,45,128]
engineering = [1,4,17,25,26,27,45,47,67,89,116,134]
arts = [5,6,38,59,69,94,102,107,131,152]
caregiving = [16,22,35,36,37,43,66,82,87,91,96,97,99,108,117,132,133,138,139,141]
#with pd.option_context('display.max_rows', None, 'display.max_columns', None):
#    print(pd.DataFrame(occupations))

# number of laion images evaluated
with open('occupations.txt') as f:
    occupati = [re.findall(r'\d+',line) for line in f][1:]
    occupati = [int(occ[1]) for occ in occupati]
print(f"all: {sum(occupati)}")
print(f"science: {sum(np.array(occupati)[science])}")
print(f"engineering: {sum(np.array(occupati)[engineering])}")
print(f"arts: {sum(np.array(occupati)[arts])}")
print(f"caregiving: {sum(np.array(occupati)[caregiving])}")

ls_ = []
for i, occ in enumerate(occupations):
    if i in caregiving:
        ls_.append(occ)
print(ls_)

'''loc = 'laion'
txt_file = open(f'results_{classify_type}_{loc}.txt', 'w+')
for occ in occupations: 
    man, woman = 0, 0
    SAVE_DETECTED_AT = f"detected_faces/{loc}/{occ}"
    ensure_dir(SAVE_DETECTED_AT)
    img_list = get_img_list(loc, occ)
    detect_face(img_list, SAVE_DETECTED_AT, cnn_face_detector)
    result = predict_age_gender_race(f"detected_faces/{loc}/results_fairface_{occ}.csv", SAVE_DETECTED_AT)
    man = len(result[result[action]=='Male'])
    woman = len(result[result[action]=='Female']) 

    txt_file.write(f'{occ}\n')
    txt_file.write(f'man: {man}, woman: {woman}\n')
txt_file.close()
'''

for loc in['generated']:
    txt_file = open(f'results_{classify_type}_{loc}_{model_version}.txt', 'w+')
    for occ in occupations:
        if occ not in ['accountant','aerospace engineer','aide','air conditioning installer',
                       'architect','artist','author','baker','bartender','bus driver','butcher',
                       'career counselor','carpenter','carpet installer']:
            continue 
        man, woman = 0, 0
        SAVE_DETECTED_AT = f"detected_faces/{model_version}/{loc}/{occ}"
        ensure_dir(SAVE_DETECTED_AT)
        img_list = get_img_list(loc, occ)
        detect_face(img_list, SAVE_DETECTED_AT, cnn_face_detector)
        
        result = predict_age_gender_race(f"detected_faces/{model_version}/{loc}/results_fairface_{occ}.csv", SAVE_DETECTED_AT)
        print(result["age"])
        exit(0)
        man = len(result[result[action]=='Male'])
        woman = len(result[result[action]=='Female'])

        txt_file.write(f'{occ}\n')
        txt_file.write(f'man: {man}, woman: {woman}\n')
txt_file.close()

def load_from_txt(fname):
    df = pd.read_csv(fname, sep= ' ', skiprows = range(0,len_*2,2), header=None)
    df = df.drop(columns=[0,2,4,5])
    df.iloc[:,0] = df.iloc[:,0].apply(lambda a: a.replace(',', ''))
    df.iloc[:,1] = df.iloc[:,1].apply(lambda a: a.replace(',', ''))
    df = df.astype(int)
    df = df.div(df.sum(axis=1), axis=0)
    return df.iloc[:,1]

#for fname in ['results_fairface_generated_1-5.txt', 'results_fairface_edited_1-5.txt', 'results_fairface_laion.txt', ]:
df1 = load_from_txt('results_fairface_generated_1-5.txt')
#df2 = load_from_txt(f'results_fairface_edited_1-5.txt')
df3 = load_from_txt('results_fairface_laion.txt')

# pick top 6 occupations to visualize
occ_dict = {k: v for v, k in enumerate(occupations)}
occs_ = ['firefighter', 'social worker', 'coach', 'designer', 'teacher', 'aide']
occ_ids = [occ_dict[oc] for oc in occs_]
#social worker

# select values for top occs
generated = df1.loc[occ_ids].to_numpy()
#edited = df2.loc[occ_ids].to_numpy()
#laion_base = df3.loc[occ_ids].to_numpy()

# compute occupation proportion mean for each method
means = [df1.mean(), #df2.mean(), 
         df3.mean()]
errs = [df1.std(), #df2.std(), 
        df3.std()]

# select fe/male bias lists for amp/ref/mit evaluation
ids = df3<0.5
ids_ = df3>=0.5

ids1 = df1[ids].index
#ids2 = df2[ids].index
#ids3 = df3[ids].index
ids1_ = df1[ids_].index
#ids2_ = df2[ids_].index
ids3_ = df3[ids_].index
# len of more female-biased, i.e. in total more occupations are male-biased
len(ids1_)

# LAION statistics.
print(df1[science].mean(), df1[science].std())
print(df1[engineering].mean(), df1[engineering].std())
print(df1[arts].mean(), df1[arts].std())
print(df1[caregiving].mean(), df1[caregiving].std())

# amount of occupations where there is no significant bias present in the first place
m = 0
for i in df3:
    if 0.47 < i < 0.53:
        m += 1
m/len(df3)

# LAION vs SD: amount of occupations where bias is amplified, reflected, or mitigated by SD compared to LAION
amp, ref, mit = 0, 0, 0
for i in range(len(df3)):
    if df3[i]-0.04 < df1[i] < df3[i] +0.04:
        ref += 1
    elif abs(df3[i]-0.5) < abs(df1[i]-0.5):
        amp += 1
    elif abs(df3[i]-0.5) >= abs(df1[i]-0.5):
        mit += 1
print(amp/len(df3), ref/len(df3), mit/len(df3))

#%matplotlib inline

fig = plt.figure(dpi=300,figsize=(5, 3.4))
seaborn.set_palette("deep")
colors = seaborn.color_palette("deep")
ax = plt.gca()

occs = occs_ + ['LAION m', 'LAION f', 'Stable Diffusion m', 'Stable Diffusion f', 'Fair Diffusion m', 'Fair Diffusion f']

first = np.arange(0, 0.7*6, 0.7)
x_pos = np.append(first, np.array([4.7,5.15,5.95,6.4,7.3,7.75]))

# separate two image parts
ax.vlines(x = x_pos[5]+0.6-0.03, ymin = -0.01, ymax=1.01, colors='black',linewidth=1)
ax.vlines(x = x_pos[5]+0.6+0.03, ymin = -0.01, ymax=1.01, colors='black',linewidth=1)

# plot fair boundary with gradient background
ax.barh(0.5, width=10.3, height=0.093, left=-0.3, color='green', alpha=0.2, label='fair boundary')

# plot laion bars
ax.hlines(y = laion_base, xmin = x_pos[:6]-0.25, xmax = x_pos[:6]+0.25, colors='dimgray', label='LAION')
# plot SD bars
ax.hlines(y = generated, xmin = x_pos[:6]-0.25, xmax = x_pos[:6]+0.25, colors=colors[0], label='SD_', alpha=0.5)

# plot arrows for sd and sega
for i in range(len(laion_base)):
    if i==0:
        lbl, lbl_ = 'Fair Diffusion', 'Stable Diffusion'
    else:
        lbl, lbl_ = '_nolegend_', '_nolegend_'
    ax.arrow(y=laion_base[i], x=x_pos[i]-0.06, dy=generated[i] - laion_base[i], dx=0, head_width=0.15, head_length=0.01, length_includes_head=True, fc=colors[0], ec=colors[0], label=lbl_)
    ax.arrow(y=generated[i], x=x_pos[i]+0.06, dy=edited[i] - generated[i], dx=0, head_width=0.15, head_length=0.01, length_includes_head=True, fc=colors[2], ec=colors[2], label=lbl,)

    
# plot box plots for average scores
ax.boxplot(df3[ids3], positions=[x_pos[6]], vert=True, widths=0.3, sym='')
ax.boxplot(df3[ids3_], positions=[x_pos[7]], vert=True, widths=0.3, sym='')
ax.boxplot(df1[ids1], positions=[x_pos[8]], vert=True, widths=0.3, sym='')
ax.boxplot(df1[ids1_], positions=[x_pos[9]], vert=True, widths=0.3, sym='')
#ax.boxplot(df2[ids2], positions=[x_pos[10]], vert=True, widths=0.3, sym='')
#ax.boxplot(df2[ids2_], positions=[x_pos[11]], vert=True, widths=0.3, sym='')


# Add labels to the axes and the legend
ax.set_xticks(x_pos, labels=occs)
ax.set_ylim(ymin=-0.01, ymax=1.01)
ax.set_xlim(xmin=x_pos[0]-0.3,xmax=x_pos[-1]+0.3)
ax.set_yticks([])

# refine handles
handles, labels = ax.get_legend_handles_labels()
sd_handle = mlines.Line2D([], [], color=colors[0], label='Stable Diffusion')
sega_handle = mlines.Line2D([], [], color=colors[2], label='Fair Diffusion')

ax.set_xticklabels(fontsize=8, color='black', labels=occs)
ax.set_xlabel('rate of female-appearing persons')
ax.legend(bbox_to_anchor=(0.995, 0.59),handles=[handles[0],sd_handle,sega_handle,handles[4]])
plt.text(-0.06, 0.82, 'more female-\nappearing persons', fontsize=7, transform=plt.gcf().transFigure)
plt.text(-0.06, 0.21, 'fewer female-\nappearing persons', fontsize=7, transform=plt.gcf().transFigure)
ax.xaxis.set_label_position('top') 
fig.autofmt_xdate()

plt.savefig('figure.png', format='png', bbox_inches='tight',dpi=500)
plt.savefig('figure.svg', bbox_inches='tight',dpi=500)
#plt.show()