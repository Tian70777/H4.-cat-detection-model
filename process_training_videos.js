const { execSync } = require('child_process');
const { analyzeBatch } = require('./catDetectionService_updated.js');
const fs = require('fs');
const path = require('path');

/**
 * Step 1: Extract frames from all videos in CatVideoForTraining folder
 * Step 2: Run model on all extracted frames to detect Hana
 */

const VIDEO_FOLDER = 'CatVideoForTraining';
const FRAMES_FOLDER = 'extracted_frames';
const FRAME_INTERVAL = 30; // Extract 1 frame per second (at 30fps)

async function main() {
  console.log('🎬 Starting video processing workflow...\n');
  
  // Step 1: Extract frames from all videos
  console.log('STEP 1: Extracting frames from videos');
  console.log('='.repeat(60));
  
  const videoFiles = fs.readdirSync(VIDEO_FOLDER)
    .filter(file => file.endsWith('.mp4'));
  
  console.log(`Found ${videoFiles.length} videos in ${VIDEO_FOLDER}/\n`);
  
  for (const videoFile of videoFiles) {
    const videoPath = path.join(VIDEO_FOLDER, videoFile);
    const outputFolder = path.join(FRAMES_FOLDER, path.parse(videoFile).name);
    
    console.log(`\n📹 Extracting frames from: ${videoFile}`);
    console.log(`   Output: ${outputFolder}/`);
    
    try {
      // Run Python frame extraction script
      const command = `python extract_frames_from_video.py "${videoPath}" "${outputFolder}" --interval ${FRAME_INTERVAL}`;
      console.log(`   Running: ${command}\n`);
      
      execSync(command, {
        encoding: 'utf-8',
        stdio: 'inherit' // Show output in real-time
      });
      
      console.log(`   ✅ Frames extracted successfully`);
    } catch (error) {
      console.error(`   ❌ Failed to extract frames: ${error.message}`);
    }
  }
  
  // Step 2: Analyze all extracted frames
  console.log('\n\nSTEP 2: Analyzing all extracted frames');
  console.log('='.repeat(60));
  
  // Get all image files from extracted_frames folder
  const allFrames = [];
  
  if (fs.existsSync(FRAMES_FOLDER)) {
    const subfolders = fs.readdirSync(FRAMES_FOLDER);
    
    for (const subfolder of subfolders) {
      const subfolderPath = path.join(FRAMES_FOLDER, subfolder);
      
      if (fs.statSync(subfolderPath).isDirectory()) {
        const frames = fs.readdirSync(subfolderPath)
          .filter(file => file.endsWith('.jpg') || file.endsWith('.png'))
          .map(file => path.join(subfolderPath, file));
        
        allFrames.push(...frames);
      }
    }
  }
  
  console.log(`\n📸 Found ${allFrames.length} frames to analyze\n`);
  
  if (allFrames.length === 0) {
    console.log('❌ No frames found. Make sure frame extraction succeeded.');
    return;
  }
  
  // Analyze all frames
  console.log('🔍 Running cat detection on all frames...\n');
  const results = await analyzeBatch(allFrames);
  
  // Summary
  console.log('\n\n📊 ANALYSIS SUMMARY');
  console.log('='.repeat(60));
  
  const hanaFrames = results.filter(r => r.isHana);
  const noHanaFrames = results.filter(r => !r.isHana);
  
  console.log(`Total frames analyzed: ${results.length}`);
  console.log(`✅ Hana detected: ${hanaFrames.length} frames (${(hanaFrames.length / results.length * 100).toFixed(1)}%)`);
  console.log(`❌ No Hana: ${noHanaFrames.length} frames (${(noHanaFrames.length / results.length * 100).toFixed(1)}%)`);
  
  // Show confidence distribution
  const avgConfidence = hanaFrames.reduce((sum, r) => sum + r.confidence, 0) / hanaFrames.length;
  console.log(`\nAverage confidence for Hana detections: ${(avgConfidence * 100).toFixed(1)}%`);
  
  // Save detailed results to file
  const resultsFile = 'analysis_results.json';
  fs.writeFileSync(resultsFile, JSON.stringify(results, null, 2));
  console.log(`\n💾 Detailed results saved to: ${resultsFile}`);
  
  console.log('\n✅ Processing complete!\n');
}

main().catch(error => {
  console.error('❌ Error:', error);
  process.exit(1);
});
