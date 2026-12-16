# Likely questions and short answers

**What is your own contribution, and what is from other work?**
BIGUS makes a still 3D model from ultrasound slices. We extended it to a beating heart and tested it on 21 new patients. Some parts exist elsewhere: warm start is a common trick, moving Gaussians were used on MRI (Dyna3DGR), and outlining only two moments and tracking between them is used by FeEcho4D. Mixing the patient's motion with a typical heartbeat is something we did not see in the papers we read.

**Are you the first to do this?**
We found no published work that uses moving Gaussians on heart ultrasound, but a search can miss papers. The BIGUS authors named moving hearts as future work.

**How is this different from Echo4DMesh?**
They build the shape from outlines of standard 2D views. We model the ultrasound image itself, so we can also show new slices. But their outlines are automatic, and they tested on patients with heart disease and against CT scans. We did not.

**Why don't you compare your numbers with those papers?**
We show the published scores on one slide for context, but the data, tasks and measures are different, so they are not a ranking. A fair comparison runs both methods on the same patients. We did that with a standard motion tracker (next question).

**Do you need Gaussians at all? Would normal motion tracking work?**
For the timing, we cannot show that Gaussians are better. We built a standard tracker with the same images, outlines and typical heartbeat. On the 21 test patients it has 4.4% error and we have 4.0%. We are better in only 11 of 21 patients, and the difference is not significant (p = 0.20). What the Gaussians add is one model that follows the motion and also draws new ultrasound slices. The standard tracker is our own version, not the code of another paper.

**Your shape overlap (95.2%) is higher than Echo4DMesh and FeEcho4D. Are you better?**
No, we cannot say that. We are given two correct outlines and they are not. A straight line between the same two outlines already gets 94.5%.

**BIGUS reports 67 dB. Why do you only get about 34?**
That is their fetal brain data. On their two harder datasets BIGUS reports 34.4 and 34.7 dB, close to ours. The data and the number of slices differ, so it is not a direct comparison.

**Is the standard tracker faster?**
Yes. It took under a minute per patient on our laptop. Ours takes about 5 to 8 minutes, because it also builds the image model.

**UltraVoxelGS found simple interpolation to be the worst. Why does mixing beat you on PSNR?**
Our slices are evenly spaced and perfectly aligned, which probably makes mixing easy. We have not tested that.

**What is a Gaussian?**
A small soft blob in 3D with a position, size, direction and brightness. Many of them together make the picture.

**Why not train a neural network on many patients?**
The image model is fitted to each patient, so it needs no large training set. Only the typical heartbeat and the settings come from our 12 tuning patients.

**Who drew the outlines?**
Nobody by hand. They are cut from the reference shape made by the scanner's software. That is also what we compare against, so our error is the difference from that software, not from a doctor.

**Do you predict how much blood the heart pumps?**
No. That percentage comes from the two outlined moments. We estimate what happens between them.

**Why measure the error in % of blood pumped per beat?**
So that small and large hearts count equally. On average our error is 3.95%, or 2.5 ml.

**Simple mixing has a higher PSNR. Why use Gaussians?**
That is true, and we say so. Mixing averages two slices, which PSNR rewards. Our model keeps the ultrasound texture more realistic (BFS), and it also gives 3D motion. Mixing alone does not, but a standard tracker can give motion too.

**Is the motion really useful, or is it just the typical heartbeat?**
Both matter. Motion only: 5.4%. Typical heartbeat only: 6.3%. Together: 3.95%, better than the typical heartbeat in 18 of 21 patients. Motion only is not significantly better than the typical heartbeat (p = 0.14).

**How do you know you did not tune on the test patients?**
The settings were saved to `docs/locked_settings.json` before any test patient was processed, and the test was scored once.

**Why did the fast heart fail?**
The tracked motion is poor for that patient (16.8% error on its own). We have not confirmed why, and one patient cannot prove that speed is the cause.

**Would it work in a hospital today?**
No. It needs two outlined moments, and our slices were perfectly aligned because they were cut from 3D recordings. We also did not test hearts that pump less than 40%.

**How fast is it?**
About 5 to 8 minutes per heartbeat on a laptop with an RTX 5060 (8 GB). It is not real time.

**Are these really 33 different patients?**
They are 33 different exams. The dataset has no patient IDs, so we assume they are different people.

**Where is the data from?**
EchoXFlow, a public heart ultrasound dataset (license CC BY-NC-SA 4.0).
