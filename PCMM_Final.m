function result = PCMM_Final(dataRoot)
% 保存为 PCMM_Final.m。在 MATLAB 中运行 result = PCMM_Final("原始数据目录");
% 默认读取当前目录下的 Dataset。需要 Deep Learning、Signal Processing、
% Statistics and Machine Learning Toolbox。每次运行在当前目录新建结果文件夹。
% 同一记录按时间切分，评估该记录后段的泄漏识别能力。每种工况组合对应一次采集。
% 默认 A1/P1/H1。请核对下方采样率、RAW 格式与通道配置。
if nargin==0, dataRoot=fullfile(pwd,'Dataset'); end
[ok,info]=fileattrib(char(dataRoot));
assert(ok && isscalar(info) && info.directory,'请指定原始数据目录。');
oldDir=pwd;
oldRng=rng;
restoreDir=onCleanup(@()cd(oldDir));
restoreRng=onCleanup(@()rng(oldRng));
[~,id]=fileparts(tempname);
out=fullfile(oldDir,['PCMM_' id]);
mkdir(out);
cd(out);
cfg=configuration();
cfg.dataRoot=string(info.Name);
rng(cfg.randomSeed,'twister');
prepareData(cfg);
D=load(cfg.preparedFile);
reference=buildIndependentReferenceV7(D,cfg);
save(cfg.referenceFile,'reference','cfg','-v7.3');
clear D reference
trainEncoder(cfg);
A=load(cfg.autoencoderFile,'autoencoderGatePassed');
if A.autoencoderGatePassed
    encodeTrain(cfg);
    generatePool(cfg);
    consensus(cfg);
else
    warning('自编码器未通过验证，使用真实样本。');
    consensusGatePassed=false;
    save(cfg.v8bSelectedFile,'consensusGatePassed');
end
result=finalEvaluation(cfg);
result.outputFolder=out;
fprintf('结果目录 %s\n',out);
end

function cfg=configuration()
%% Sensors
cfg.sensorTokens = ["A1","P1","H1"];
cfg.supportedExtensions = [".csv",".raw",".wav",".mat",".txt",".dat"];

%% Sampling/windowing

cfg.windowLength = 2048;
cfg.hopLength = cfg.windowLength;
cfg.maxWindowsPerRecord = 30;
cfg.defaultFs = struct( ...
    "A1",51200,"A2",51200, ...
    "P1",51200,"P2",51200, ...
    "H1",8000,"H2",8000);

%% Hydrophone RAW
cfg.rawDataType = "int16";
cfg.rawNumChannels = 2;
cfg.rawChannelToUse = 0; % 0: automatically choose the active channel.

%% Classes
cfg.leakClasses = ["NL","OL","LC","CC","GL"];

%% Paths
cfg.preparedFile = fullfile( ...
    pwd,'prepared_pcmm_dataset_timeblock.mat');

cfg.autoencoderFile = fullfile( ...
    pwd,'PCMM_V7_RealManifold_Autoencoder.mat');

cfg.latentDataFile = fullfile( ...
    pwd,'PCMM_V7_LatentDataset.mat');

cfg.referenceFile = fullfile( ...
    pwd,'PCMM_V7_IndependentReference.mat');

%% General
cfg.randomSeed = 20260716;
cfg.commonFs = 8000;
cfg.executionEnvironment = "auto";
cfg.gradientThreshold = 5;

%% Autoencoder
cfg.aeEpochs = 180;
cfg.aeMiniBatchSize = 40;
cfg.aeLearnRate = 2e-4;
cfg.aePatience = 20;
cfg.aeValidationEveryEpochs = 2;
cfg.aeCheckpointEveryEpochs = 20;

cfg.aeBaseFilters = 32;
cfg.latentChannels = 16;
cfg.aeGroupCount = 8;

cfg.lambdaAETime = 1.00;
cfg.lambdaAEDifference = 0.35;
cfg.lambdaAESpectrum = 0.20;
cfg.lambdaAEPhysics = 0.08;
cfg.lambdaAEMoment = 0.12;
cfg.lambdaAELatentRegularization = 0.01;

% Autoencoder quality gate.
cfg.aeMaximumValidationNRMSE = 0.35;
cfg.aeMinimumMeanCorrelation = 0.85;
cfg.aeMaximumChannelNRMSE = 0.50;

%% Independent quality gates
cfg.minimumIndependentLeakAccuracy = 0.60;
cfg.minimumIndependentLeakRecall = 0.40;
cfg.minimumIndependentSteadyEnvironmentAccuracy = 0.60;
cfg.minimumIndependentSteadyEnvironmentRecall = 0.40;
cfg.minimumIndependentTopologyAccuracy = 0.75;
cfg.minimumIndependentTopologyRecall = 0.60;
cfg.maximumMedianPrototypeRadius = 3.0;
cfg.maximumFarOutlierFraction = 0.20;
cfg.maximumDuplicateLikeFraction = 0.05;

%% Augmentation search
cfg.featureCountCandidates = [40 80 126];
cfg.boxConstraintCandidates = [0.1 1 10];
cfg.scoreTemperatureCandidates = [0.5 1 2];

cfg.v8GeneratedFile = fullfile( ...
    pwd,'PCMM_V8_LocalManifold_IndependentAudit.mat');

%% Search grid
cfg.v8AnchorRetentionCandidates = [0.35 0.55 0.75];
cfg.v8JitterScaleCandidates = [0.02 0.05 0.10 0.15];
cfg.v8PartnerDirichletAlpha = 2.0;
cfg.v8LocalPCARank = 8;

cfg.v8SearchSeeds = 3;
cfg.v8SearchSamplesPerCell = 1;

%% Candidate pool
cfg.v8RobustSeeds = 10;
cfg.v8RobustSamplesPerCell = 2;

cfg.v8bSelectedFile = fullfile( ...
    pwd,'PCMM_V8b_ConsensusSelected.mat');

cfg.v8bAugmentationFile = fullfile( ...
    pwd,'PCMM_V8b_AugmentationValidation.mat');

cfg.v8bLinearFeatureCount = 80;
cfg.v8bKNNNeighbors = 7;
cfg.v8bMaximumPerCell = 2;

cfg.v8bMinimumSelectedSamples = 30;
cfg.v8bMinimumRepresentedCells = 20;
cfg.v8bMinimumPerLeakClass = 4;

cfg.v8bMinimumConsensusLeakAccuracy = 0.85;
cfg.v8bMinimumConsensusLeakRecall = 0.65;
cfg.v8bMinimumIndividualLeakAccuracy = 0.70;

cfg.v8bMinimumSteadyEnvironmentAccuracy = 0.85;
cfg.v8bMinimumSteadyEnvironmentRecall = 0.70;

cfg.v8bMinimumTopologyAccuracy = 0.90;
cfg.v8bMinimumTopologyRecall = 0.85;

cfg.v8bMaximumMedianPrototypeRadius = 2.8;
cfg.v8bMaximumDuplicateFraction = 0.05;
cfg.v8bMaximumFarOutlierFraction = 0.00;

% Conservative augmentation search.
cfg.v8bAugmentationFractions = [0.25 0.50 1.00];
cfg.v8bSyntheticWeights = [0.02 0.05 0.10 0.20];
end

function prepareData(cfg)
[records,fileIndex] = discoverLeakRecords(cfg);

fprintf("识别到原始实验记录：%d\n",height(records));
fprintf("完整记录：%d\n",nnz(records.IsComplete));

records = records(records.IsComplete,:);
records = records(ismember(records.Leak,cfg.leakClasses),:);

XCell = {};
leakCell = {};
envCell = {};
topoCell = {};
recordCell = {};
windowCell = {};
fileCell = {};
skipped = strings(0,2);

for r = 1:height(records)
    recordRow = records(r,:);

    try
        [signals,fsUsed,fileUsed] = readMultimodalRecord(recordRow,cfg);
    catch ME
        skipped(end+1,:) = [recordRow.RecordKey,string(ME.message)]; %#ok<SAGROW>
        continue;
    end

    minLength = min(cellfun(@numel,signals));
    if minLength<cfg.windowLength
        skipped(end+1,:) = [recordRow.RecordKey, ...
            "重采样后长度小于窗口长度"]; %#ok<SAGROW>
        continue;
    end

    starts = 1:cfg.hopLength:(minLength-cfg.windowLength+1);

    if numel(starts)>cfg.maxWindowsPerRecord
        pick = round(linspace(1,numel(starts),cfg.maxWindowsPerRecord));
        starts = starts(pick);
    end

    for w = 1:numel(starts)
        segment = zeros(cfg.windowLength,numel(signals),"single");

        for c = 1:numel(signals)
            x = double(signals{c}( ...
                starts(w):starts(w)+cfg.windowLength-1));
            x = detrend(x);
            % Preserve record/window amplitude differences.
            % Channel-level normalization is applied after record-level split.
            segment(:,c) = single(x);
        end

        XCell{end+1,1} = segment; %#ok<SAGROW>
        leakCell{end+1,1} = recordRow.Leak; %#ok<SAGROW>
        envCell{end+1,1} = recordRow.Environment; %#ok<SAGROW>
        topoCell{end+1,1} = recordRow.Topology; %#ok<SAGROW>
        recordCell{end+1,1} = recordRow.RecordID; %#ok<SAGROW>
        windowCell{end+1,1} = starts(w); %#ok<SAGROW>
        fileCell{end+1,1} = strjoin(fileUsed," | "); %#ok<SAGROW>
    end

    if mod(r,5)==0 || r==height(records)
        fprintf("已处理 %d/%d 条记录，累计窗口 %d。\n", ...
            r,height(records),numel(XCell));
    end
end

if ~isempty(skipped), writetable(array2table(skipped,VariableNames=["RecordKey","Reason"]),"skipped_records.csv"); end
if isempty(XCell)
    error("没有成功生成任何多模态窗口，请检查 skipped_records.csv。");
end

X = cat(3,XCell{:});
leakLabel = string(leakCell);
environmentLabel = string(envCell);
topologyLabel = string(topoCell);
recordID = string(recordCell);
startSample = cell2mat(windowCell);
sourceFiles = string(fileCell);

leakClasses = unique(leakLabel,"stable");
environmentClasses = unique(environmentLabel,"stable");
topologyClasses = unique(topologyLabel,"stable");

assert(all(ismember(cfg.leakClasses,leakClasses)),'缺少泄漏类别，请检查数据或传感器配置。');
assert(numel(environmentClasses)>1 && numel(topologyClasses)>1,'需要多种工况和拓扑。');
assert(all(isfinite(X),'all'),'存在非有限信号。');
trainMask=false(size(recordID));
gapMask=trainMask;
validationMask=trainMask;
testMask=trainMask;
for id=unique(recordID,'stable')'
    rows=find(recordID==id);
    n=numel(rows);
    assert(n>=10 && all(diff(startSample(rows))>=cfg.windowLength), ...
        '记录 %s 需要至少 10 个不重叠窗口。',id);
    a=floor(.60*n);
    b=a+max(1,round(.10*n));
    c=b+max(1,floor(.15*n));
    trainMask(rows(1:a))=true;
    gapMask(rows(a+1:b))=true;
    validationMask(rows(b+1:c))=true;
    testMask(rows(c+1:end))=true;
end
key=findgroups(leakLabel,environmentLabel,topologyLabel);
counts=accumarray(key(trainMask),1);
assert(numel(counts)==numel(leakClasses)*numel(environmentClasses)*numel(topologyClasses) ...
    && all(counts>=3),'每个泄漏类别、环境和拓扑组合至少需要三个训练窗口，请检查缺失记录。');
channelMean = mean(X(:,:,trainMask),[1 3]);
channelStd = std(X(:,:,trainMask),0,[1 3])+1e-6;
X = (X-channelMean)./channelStd;

metadata = table(leakLabel,environmentLabel,topologyLabel,recordID, ...
    startSample,sourceFiles,gapMask,trainMask,validationMask,testMask);

save(cfg.preparedFile,"X","metadata","records","fileIndex","skipped", ...
    "leakClasses","environmentClasses","topologyClasses", ...
    "channelMean","channelStd","fsUsed","cfg","-v7.3");

writetable(metadata,'timeblock_manifest.csv');
end

function trainEncoder(cfg)
assert(isfile(cfg.preparedFile), ...
    'Missing %s.',cfg.preparedFile);

D = load(cfg.preparedFile);

X = single(D.X);
trainIndex = find(D.metadata.trainMask);
validationIndex = find( ...
    D.metadata.validationMask);

signalLength = size(X,1);
numChannels = size(X,2);

executionEnvironment = cfg.executionEnvironment;

if executionEnvironment=="auto"
    if canUseGPU
        executionEnvironment = "gpu";
    else
        executionEnvironment = "cpu";
    end
end

rng(cfg.randomSeed+510,'twister');
[encoder,decoder,latentLength] = ...
    buildRealManifoldAutoencoderV7( ...
        signalLength,numChannels,cfg);

fprintf('\n===== A51 V7 real-manifold autoencoder =====\n');
fprintf('Train/validation windows: %d/%d\n', ...
    numel(trainIndex),numel(validationIndex));
fprintf('Signal length/channels: %d/%d\n', ...
    signalLength,numChannels);
fprintf('Latent length/channels: %d/%d\n', ...
    latentLength,cfg.latentChannels);
fprintf('Execution environment: %s\n', ...
    char(executionEnvironment));

rng(cfg.randomSeed+510,'twister');

encoderAverage = [];
encoderAverageSquared = [];
decoderAverage = [];
decoderAverageSquared = [];
iteration = 0;

bestEncoder = [];
bestDecoder = [];
bestValidationLoss = Inf;
bestEpoch = 0;
patienceCounter = 0;

history = table( ...
    zeros(0,1),zeros(0,1),zeros(0,1), ...
    zeros(0,1),zeros(0,1),zeros(0,1), ...
    zeros(0,1),zeros(0,1), ...
    'VariableNames',{ ...
        'Epoch','Total','Time','Difference', ...
        'Spectrum','Physics','Moment', ...
        'LatentRegularization'});

validationHistory = table( ...
    zeros(0,1),zeros(0,1), ...
    'VariableNames',{'Epoch','ValidationLoss'});

for epoch = 1:cfg.aeEpochs

    shuffled = trainIndex( ...
        randperm(numel(trainIndex)));

    epochLoss = zeros(0,7);

    for batchStart = ...
            1:cfg.aeMiniBatchSize:numel(shuffled)

        rows = batchStart:min( ...
            batchStart+cfg.aeMiniBatchSize-1, ...
            numel(shuffled));

        dataIndex = shuffled(rows);
        B = numel(dataIndex);

        XBatch = reshape( ...
            X(:,:,dataIndex), ...
            signalLength,1,numChannels,B);

        dlX = dlarray(XBatch,'SSCB');

        if executionEnvironment=="gpu"
            dlX = gpuArray(dlX);
        end

        [encoderGradients,decoderGradients, ...
         encoderState,decoderState,losses] = ...
            dlfeval( ...
                @modelGradientsAutoencoderV7, ...
                encoder,decoder,dlX,cfg);

        encoder.State = encoderState;
        decoder.State = decoderState;

        encoderNorm = ...
            pcmmGlobalL2NormV7( ...
                encoderGradients);

        decoderNorm = ...
            pcmmGlobalL2NormV7( ...
                decoderGradients);

        if encoderNorm > cfg.gradientThreshold
            encoderGradients = dlupdate( ...
                @(gradient) gradient.*( ...
                cfg.gradientThreshold/encoderNorm), ...
                encoderGradients);
        end

        if decoderNorm > cfg.gradientThreshold
            decoderGradients = dlupdate( ...
                @(gradient) gradient.*( ...
                cfg.gradientThreshold/decoderNorm), ...
                decoderGradients);
        end

        iteration = iteration+1;

        [encoder,encoderAverage, ...
         encoderAverageSquared] = adamupdate( ...
            encoder,encoderGradients, ...
            encoderAverage, ...
            encoderAverageSquared,iteration, ...
            cfg.aeLearnRate);

        [decoder,decoderAverage, ...
         decoderAverageSquared] = adamupdate( ...
            decoder,decoderGradients, ...
            decoderAverage, ...
            decoderAverageSquared,iteration, ...
            cfg.aeLearnRate);

        lossVector = gather(extractdata([ ...
            losses.Total,losses.Time, ...
            losses.Difference,losses.Spectrum, ...
            losses.Physics,losses.Moment, ...
            losses.LatentRegularization]));

        epochLoss(end+1,:) = ...
            lossVector; %#ok<AGROW>
    end

    meanLoss = mean(epochLoss,1);

    history = [history;table( ...
        epoch,meanLoss(1),meanLoss(2), ...
        meanLoss(3),meanLoss(4), ...
        meanLoss(5),meanLoss(6), ...
        meanLoss(7), ...
        'VariableNames', ...
        history.Properties.VariableNames)]; %#ok<AGROW>

    validationLoss = NaN;

    if mod(epoch,cfg.aeValidationEveryEpochs)==0

        validationLoss = ...
            localValidationLoss( ...
                encoder,decoder,X, ...
                validationIndex,cfg, ...
                executionEnvironment);

        validationHistory = [validationHistory; ...
            table(epoch,validationLoss, ...
            'VariableNames', ...
            validationHistory.Properties.VariableNames)]; %#ok<AGROW>

        if validationLoss < bestValidationLoss-1e-6
            bestValidationLoss = validationLoss;
            bestEncoder = encoder;
            bestDecoder = decoder;
            bestEpoch = epoch;
            patienceCounter = 0;
        else
            patienceCounter = ...
                patienceCounter+1;
        end
    end

    fprintf(['Epoch %3d/%3d | Total %.4f | ' ...
        'Time %.4f | Diff %.4f | Spec %.4f | ' ...
        'Physics %.4f | Moment %.4f | Val %.4f\n'], ...
        epoch,cfg.aeEpochs,meanLoss(1), ...
        meanLoss(2),meanLoss(3), ...
        meanLoss(4),meanLoss(5), ...
        meanLoss(6),validationLoss);

    if mod(epoch,cfg.aeCheckpointEveryEpochs)==0
        save(sprintf( ...
            'PCMM_V7_AE_checkpoint_%03d.mat',epoch), ...
            'encoder','decoder','cfg','epoch', ...
            'history','validationHistory','-v7.3');
    end

    if patienceCounter >= cfg.aePatience
        fprintf('AE early stopping at epoch %d.\n',epoch);
        break;
    end
end

if isempty(bestEncoder)
    bestEncoder = encoder;
    bestDecoder = decoder;
    bestEpoch = epoch;
end

encoder = bestEncoder;
decoder = bestDecoder;

validationMetrics = evaluateAutoencoderV7( ...
    encoder,decoder,X(:,:,validationIndex), ...
    cfg.aeMiniBatchSize,executionEnvironment);

autoencoderGatePassed = ...
    validationMetrics.NRMSE <= ...
        cfg.aeMaximumValidationNRMSE && ...
    validationMetrics.MeanCorrelation >= ...
        cfg.aeMinimumMeanCorrelation && ...
    max(validationMetrics.ChannelNRMSE) <= ...
        cfg.aeMaximumChannelNRMSE;

save(cfg.autoencoderFile, ...
    'encoder','decoder','latentLength', ...
    'signalLength','numChannels','cfg', ...
    'history','validationHistory', ...
    'validationMetrics', ...
    'autoencoderGatePassed','bestEpoch', ...
    '-v7.3');

fprintf('\n===== A51 autoencoder audit =====\n');
fprintf('Best epoch: %d\n',bestEpoch);
fprintf('Validation NRMSE: %.4f\n', ...
    validationMetrics.NRMSE);
fprintf('Mean channel correlation: %.4f\n', ...
    validationMetrics.MeanCorrelation);
fprintf('Maximum channel NRMSE: %.4f\n', ...
    max(validationMetrics.ChannelNRMSE));
fprintf('Log-spectrum MSE: %.4f\n', ...
    validationMetrics.LogSpectrumMSE);
fprintf('AE gate passed: %d\n', ...
    autoencoderGatePassed);
fprintf('Saved: %s\n',cfg.autoencoderFile);

end

function validationLoss = localValidationLoss( ...
    encoder,decoder,X,index,cfg,executionEnvironment)

lossSum = 0;
batchCount = 0;

for batchStart = ...
        1:cfg.aeMiniBatchSize:numel(index)

    rows = batchStart:min( ...
        batchStart+cfg.aeMiniBatchSize-1, ...
        numel(index));

    dataIndex = index(rows);
    B = numel(dataIndex);

    XBatch = reshape( ...
        X(:,:,dataIndex), ...
        size(X,1),1,size(X,2),B);

    dlX = dlarray(XBatch,'SSCB');

    if executionEnvironment=="gpu"
        dlX = gpuArray(dlX);
    end

    losses = dlfeval( ...
        @localValidationCore, ...
        encoder,decoder,dlX,cfg);

    lossSum = lossSum + double(gather( ...
        extractdata(losses.Total)));

    batchCount = batchCount+1;
end

validationLoss = lossSum/max(batchCount,1);
end

function losses = localValidationCore( ...
    encoder,decoder,dlX,cfg)

[losses,~,~] = computeAutoencoderLossV7( ...
    encoder,decoder,dlX,cfg);
end

function encodeTrain(cfg)
D=load(cfg.preparedFile);
A=load(cfg.autoencoderFile);
executionEnvironment = cfg.executionEnvironment;

if executionEnvironment=="auto"
    if canUseGPU
        executionEnvironment = "gpu";
    else
        executionEnvironment = "cpu";
    end
end

trainIndex=find(D.metadata.trainMask);
[~,ZTrainRaw]=reconstructBatchesV7(A.encoder,A.decoder,D.X(:,:,trainIndex), ...
    cfg.aeMiniBatchSize,executionEnvironment);
latentMean = mean(mean(mean( ...
    ZTrainRaw,1),2),4);

latentVariance = mean(mean(mean( ...
    (ZTrainRaw-latentMean).^2,1),2),4);

latentStd = sqrt(latentVariance+1e-5);

ZAll=max(-8,min(8,(ZTrainRaw-latentMean)./latentStd));
save(cfg.latentDataFile,'ZAll','latentMean','latentStd','trainIndex','-v7.3');
end

function generatePool(cfg)
assert(isfile(cfg.preparedFile));
assert(isfile(cfg.autoencoderFile));
assert(isfile(cfg.latentDataFile));
assert(isfile(cfg.referenceFile));

D = load(cfg.preparedFile);
A = load(cfg.autoencoderFile);
L = load(cfg.latentDataFile);
R = load(cfg.referenceFile);

reference = R.reference;

leakClasses = D.leakClasses;
environmentClasses = D.environmentClasses;
topologyClasses = D.topologyClasses;

K = numel(leakClasses);
E = numel(environmentClasses);
G = numel(topologyClasses);

executionEnvironment = cfg.executionEnvironment;

if executionEnvironment=="auto"
    if canUseGPU
        executionEnvironment = "gpu";
    else
        executionEnvironment = "cpu";
    end
end

fprintf('\n===== A58 V8 local-manifold search =====\n');
fprintf('Anchor retention candidates: %s\n', ...
    mat2str(cfg.v8AnchorRetentionCandidates));
fprintf('Jitter scale candidates: %s\n', ...
    mat2str(cfg.v8JitterScaleCandidates));
fprintf('Execution environment: %s\n', ...
    char(executionEnvironment));

%% Search

AnchorRetention = zeros(0,1);
JitterScale = zeros(0,1);
MeanCompositeScore = zeros(0,1);
MeanLeakAccuracy = zeros(0,1);
MeanLeakMinRecall = zeros(0,1);
MeanSteadyEnvironmentAccuracy = zeros(0,1);
MeanTopologyAccuracy = zeros(0,1);
MeanPrototypeRadius = zeros(0,1);
MeanFarOutlierFraction = zeros(0,1);
MeanDuplicateFraction = zeros(0,1);
MeanEligibleFraction = zeros(0,1);

for retentionIndex = ...
        1:numel(cfg.v8AnchorRetentionCandidates)

    currentRetention = ...
        cfg.v8AnchorRetentionCandidates( ...
            retentionIndex);

    for jitterIndex = ...
            1:numel(cfg.v8JitterScaleCandidates)

        currentJitter = ...
            cfg.v8JitterScaleCandidates( ...
                jitterIndex);

        scoreList = zeros(cfg.v8SearchSeeds,1);
        leakList = zeros(cfg.v8SearchSeeds,1);
        leakRecallList = zeros(cfg.v8SearchSeeds,1);
        environmentList = zeros(cfg.v8SearchSeeds,1);
        topologyList = zeros(cfg.v8SearchSeeds,1);
        radiusList = zeros(cfg.v8SearchSeeds,1);
        outlierList = zeros(cfg.v8SearchSeeds,1);
        duplicateList = zeros(cfg.v8SearchSeeds,1);
        eligibleList = zeros(cfg.v8SearchSeeds,1);

        for seedIndex = 1:cfg.v8SearchSeeds

            currentSeed = cfg.randomSeed + ...
                58000 + ...
                1000*retentionIndex + ...
                100*jitterIndex + seedIndex;

            rng(currentSeed,'twister');

            [ZGenerated,anchorInfo] = ...
                generateLocalManifoldLatentsV8( ...
                    L.ZAll,(1:numel(L.trainIndex))',D.metadata(L.trainIndex,:), ...
                    leakClasses,environmentClasses, ...
                    topologyClasses, ...
                    cfg.v8SearchSamplesPerCell, ...
                    currentRetention,currentJitter, ...
                    cfg.v8PartnerDirichletAlpha, ...
                    cfg.v8LocalPCARank);

            XGenerated = ...
                decodeStandardizedLatentV7( ...
                    A.decoder,ZGenerated, ...
                    L.latentMean,L.latentStd, ...
                    40,executionEnvironment);

            audit = evaluateGeneratedIndependentV7( ...
                XGenerated,anchorInfo.LeakIndex', ...
                anchorInfo.EnvironmentIndex', ...
                anchorInfo.TopologyIndex', ...
                reference,cfg);

            adjustedScore = ...
                audit.CompositeScore + ...
                0.12*audit.EligibleFraction - ...
                0.12*audit.DuplicateLikeFraction - ...
                0.05*max(0, ...
                    audit.MedianPrototypeRadius-2.5);

            scoreList(seedIndex) = adjustedScore;
            leakList(seedIndex) = ...
                audit.LeakMetrics.Accuracy;
            leakRecallList(seedIndex) = ...
                audit.LeakMetrics.MinRecall;
            environmentList(seedIndex) = ...
                audit.SteadyEnvironmentMetrics.Accuracy;
            topologyList(seedIndex) = ...
                audit.TopologyMetrics.Accuracy;
            radiusList(seedIndex) = ...
                audit.MedianPrototypeRadius;
            outlierList(seedIndex) = ...
                audit.FarOutlierFraction;
            duplicateList(seedIndex) = ...
                audit.DuplicateLikeFraction;
            eligibleList(seedIndex) = ...
                audit.EligibleFraction;
        end

        AnchorRetention(end+1,1) = ...
            currentRetention; %#ok<SAGROW>
        JitterScale(end+1,1) = ...
            currentJitter; %#ok<SAGROW>
        MeanCompositeScore(end+1,1) = ...
            mean(scoreList); %#ok<SAGROW>
        MeanLeakAccuracy(end+1,1) = ...
            mean(leakList); %#ok<SAGROW>
        MeanLeakMinRecall(end+1,1) = ...
            mean(leakRecallList); %#ok<SAGROW>
        MeanSteadyEnvironmentAccuracy(end+1,1) = ...
            mean(environmentList); %#ok<SAGROW>
        MeanTopologyAccuracy(end+1,1) = ...
            mean(topologyList); %#ok<SAGROW>
        MeanPrototypeRadius(end+1,1) = ...
            mean(radiusList); %#ok<SAGROW>
        MeanFarOutlierFraction(end+1,1) = ...
            mean(outlierList); %#ok<SAGROW>
        MeanDuplicateFraction(end+1,1) = ...
            mean(duplicateList); %#ok<SAGROW>
        MeanEligibleFraction(end+1,1) = ...
            mean(eligibleList); %#ok<SAGROW>

        fprintf([ ...
            'Retention %.2f | Jitter %.3f | ' ...
            'Score %.4f | Leak %.3f | ' ...
            'LeakMin %.3f | SteadyEnv %.3f | ' ...
            'Topo %.3f | Radius %.3f | ' ...
            'Outlier %.3f | Duplicate %.3f | ' ...
            'Eligible %.3f\n'], ...
            currentRetention,currentJitter, ...
            mean(scoreList),mean(leakList), ...
            mean(leakRecallList), ...
            mean(environmentList), ...
            mean(topologyList),mean(radiusList), ...
            mean(outlierList),mean(duplicateList), ...
            mean(eligibleList));
    end
end

searchTable = table( ...
    AnchorRetention,JitterScale, ...
    MeanCompositeScore,MeanLeakAccuracy, ...
    MeanLeakMinRecall, ...
    MeanSteadyEnvironmentAccuracy, ...
    MeanTopologyAccuracy,MeanPrototypeRadius, ...
    MeanFarOutlierFraction, ...
    MeanDuplicateFraction,MeanEligibleFraction);

[~,bestRow] = max( ...
    searchTable.MeanCompositeScore);

selectedAnchorRetention = ...
    searchTable.AnchorRetention(bestRow);

selectedJitterScale = ...
    searchTable.JitterScale(bestRow);

fprintf('\nSelected retention/jitter: %.2f / %.3f\n', ...
    selectedAnchorRetention,selectedJitterScale);

%% Candidate pool

samplesPerSeed = ...
    K*E*G*cfg.v8RobustSamplesPerCell;

totalSamples = ...
    cfg.v8RobustSeeds*samplesPerSeed;

generatedPool = zeros( ...
    A.signalLength,A.numChannels, ...
    totalSamples,'single');

targetLeakPool = zeros(1,totalSamples);
targetEnvironmentPool = zeros(1,totalSamples);
targetTopologyPool = zeros(1,totalSamples);
seedIndexPool = zeros(totalSamples,1);

anchorInformationPool = table();
% Anchor indices refer to original metadata rows.

Seed = (1:cfg.v8RobustSeeds)';
LeakAccuracy = zeros(cfg.v8RobustSeeds,1);
LeakMinRecall = zeros(cfg.v8RobustSeeds,1);
SteadyEnvironmentAccuracy = ...
    zeros(cfg.v8RobustSeeds,1);
TopologyAccuracy = zeros(cfg.v8RobustSeeds,1);
MedianPrototypeRadius = ...
    zeros(cfg.v8RobustSeeds,1);
FarOutlierFraction = ...
    zeros(cfg.v8RobustSeeds,1);
DuplicateLikeFraction = ...
    zeros(cfg.v8RobustSeeds,1);
EligibleFraction = zeros(cfg.v8RobustSeeds,1);
GatePassed = false(cfg.v8RobustSeeds,1);

poolWriteIndex = 0;

for seedIndex = 1:cfg.v8RobustSeeds

    currentSeed = cfg.randomSeed + ...
        59000 + seedIndex;

    rng(currentSeed,'twister');

    [ZGenerated,anchorInfo] = ...
        generateLocalManifoldLatentsV8( ...
            L.ZAll,(1:numel(L.trainIndex))',D.metadata(L.trainIndex,:), ...
            leakClasses,environmentClasses, ...
            topologyClasses, ...
            cfg.v8RobustSamplesPerCell, ...
            selectedAnchorRetention, ...
            selectedJitterScale, ...
            cfg.v8PartnerDirichletAlpha, ...
            cfg.v8LocalPCARank);

    XGenerated = decodeStandardizedLatentV7( ...
        A.decoder,ZGenerated, ...
        L.latentMean,L.latentStd, ...
        40,executionEnvironment);

    audit = evaluateGeneratedIndependentV7( ...
        XGenerated,anchorInfo.LeakIndex', ...
        anchorInfo.EnvironmentIndex', ...
        anchorInfo.TopologyIndex', ...
        reference,cfg);

    rows = poolWriteIndex+(1:samplesPerSeed);

    generatedPool(:,:,rows) = XGenerated;
    targetLeakPool(rows) = anchorInfo.LeakIndex';
    targetEnvironmentPool(rows) = ...
        anchorInfo.EnvironmentIndex';
    targetTopologyPool(rows) = ...
        anchorInfo.TopologyIndex';
    seedIndexPool(rows) = seedIndex;

    anchorInfo.SeedIndex = ...
        repmat(seedIndex,height(anchorInfo),1);

    anchorInfo.GlobalIndex = rows(:);
    anchorInfo.PrimaryAnchorIndex=L.trainIndex(anchorInfo.PrimaryAnchorIndex);
    anchorInfo.PartnerAnchorIndex1=L.trainIndex(anchorInfo.PartnerAnchorIndex1);
    anchorInfo.PartnerAnchorIndex2=L.trainIndex(anchorInfo.PartnerAnchorIndex2);

    if isempty(anchorInformationPool)
        anchorInformationPool = anchorInfo;
    else
        anchorInformationPool = [ ...
            anchorInformationPool;anchorInfo]; %#ok<AGROW>
    end

    LeakAccuracy(seedIndex) = ...
        audit.LeakMetrics.Accuracy;
    LeakMinRecall(seedIndex) = ...
        audit.LeakMetrics.MinRecall;
    SteadyEnvironmentAccuracy(seedIndex) = ...
        audit.SteadyEnvironmentMetrics.Accuracy;
    TopologyAccuracy(seedIndex) = ...
        audit.TopologyMetrics.Accuracy;
    MedianPrototypeRadius(seedIndex) = ...
        audit.MedianPrototypeRadius;
    FarOutlierFraction(seedIndex) = ...
        audit.FarOutlierFraction;
    DuplicateLikeFraction(seedIndex) = ...
        audit.DuplicateLikeFraction;
    EligibleFraction(seedIndex) = ...
        audit.EligibleFraction;
    GatePassed(seedIndex) = audit.GatePassed;

    fprintf([ ...
        'Seed %2d | Leak %.3f | LeakMin %.3f | ' ...
        'SteadyEnv %.3f | Topo %.3f | ' ...
        'Radius %.3f | Outlier %.3f | ' ...
        'Duplicate %.3f | Eligible %.3f | Gate %d\n'], ...
        seedIndex,LeakAccuracy(seedIndex), ...
        LeakMinRecall(seedIndex), ...
        SteadyEnvironmentAccuracy(seedIndex), ...
        TopologyAccuracy(seedIndex), ...
        MedianPrototypeRadius(seedIndex), ...
        FarOutlierFraction(seedIndex), ...
        DuplicateLikeFraction(seedIndex), ...
        EligibleFraction(seedIndex), ...
        GatePassed(seedIndex));

    poolWriteIndex = poolWriteIndex+samplesPerSeed;
end

pooledAudit = evaluateGeneratedIndependentV7( ...
    generatedPool,targetLeakPool, ...
    targetEnvironmentPool,targetTopologyPool, ...
    reference,cfg);

qualityTable = pooledAudit.QualityTable;
qualityTable.SeedIndex = seedIndexPool;

seedMetrics = table( ...
    Seed,LeakAccuracy,LeakMinRecall, ...
    SteadyEnvironmentAccuracy, ...
    TopologyAccuracy,MedianPrototypeRadius, ...
    FarOutlierFraction,DuplicateLikeFraction, ...
    EligibleFraction,GatePassed);

save(cfg.v8GeneratedFile, ...
    'generatedPool','targetLeakPool', ...
    'targetEnvironmentPool', ...
    'targetTopologyPool','seedIndexPool', ...
    'anchorInformationPool','qualityTable', ...
    'pooledAudit', ...
    'seedMetrics','searchTable', ...
    'selectedAnchorRetention', ...
    'selectedJitterScale', ...
    'cfg','-v7.3');

writetable(searchTable, ...
    'A58_V8_parameter_search.csv');

writetable(seedMetrics, ...
    'A58_V8_seed_metrics.csv');

writetable(qualityTable, ...
    'A58_V8_independent_quality_scores.csv');

writetable(anchorInformationPool, ...
    'A58_V8_anchor_information.csv');

fprintf('候选池已生成，共 %d 个窗口。\n',totalSamples);
end

function consensus(cfg)
assert(isfile(cfg.v8GeneratedFile), ...
    'Missing %s.',cfg.v8GeneratedFile);
assert(isfile(cfg.referenceFile), ...
    'Missing %s.',cfg.referenceFile);

GData = load(cfg.v8GeneratedFile);
R = load(cfg.referenceFile);

reference = R.reference;
qualityTable = GData.qualityTable;
FGeneratedZ = GData.pooledAudit.FGeneratedZ;

XTrain = reference.FTrainZ;
YTrain = string(reference.LeakTrain(:));

leakClasses = string(reference.LeakClasses(:));
environmentClasses = string( ...
    reference.EnvironmentClasses(:));
topologyClasses = string( ...
    reference.TopologyClasses(:));

targetLeak = string(qualityTable.LeakClass);
targetEnvironment = string(qualityTable.Environment);
targetTopology = string(qualityTable.Topology);

fprintf('\n===== A60 V8b consensus-gated selection =====\n');
fprintf('Real training feature rows: %d\n',size(XTrain,1));
fprintf('V8 candidate rows: %d\n',size(FGeneratedZ,1));

%% Three independent leak classifiers

rbfModel = localFitECOC( ...
    XTrain,YTrain,leakClasses,"rbf",1);

fisherRanking = localFisherRanking( ...
    XTrain,YTrain,leakClasses);

linearFeatureCount = min( ...
    cfg.v8bLinearFeatureCount,size(XTrain,2));

linearFeatureIndex = fisherRanking( ...
    1:linearFeatureCount);

linearModel = localFitECOC( ...
    XTrain(:,linearFeatureIndex), ...
    YTrain,leakClasses,"linear",1);

knnModel = fitcknn( ...
    XTrain,categorical(YTrain,leakClasses), ...
    'NumNeighbors',cfg.v8bKNNNeighbors, ...
    'Distance','euclidean', ...
    'DistanceWeight','squaredinverse', ...
    'Standardize',false, ...
    'ClassNames',categorical( ...
        leakClasses,leakClasses));

predictedRBF = string(predict( ...
    rbfModel,FGeneratedZ));

predictedLinear = string(predict( ...
    linearModel, ...
    FGeneratedZ(:,linearFeatureIndex)));

predictedKNN = string(predict( ...
    knnModel,FGeneratedZ));

[predictedConsensus,leakVoteCount] = ...
    localMajorityVote( ...
        predictedRBF,predictedLinear, ...
        predictedKNN,leakClasses);

%% Independent environment and topology predictions

predictedEnvironment = string(predict( ...
    reference.EnvironmentModel,FGeneratedZ));

predictedTopology = string(predict( ...
    reference.TopologyModel,FGeneratedZ));

transientMask = ...
    targetEnvironment=="TRANSIENT_N";

steadyEnvironmentCorrect = ...
    predictedEnvironment==targetEnvironment;

environmentConditionPass = ...
    transientMask | steadyEnvironmentCorrect;

topologyConditionPass = ...
    predictedTopology==targetTopology;

leakConsensusCorrect = ...
    predictedConsensus==targetLeak;

% At least two of three leak models must vote for the requested class.
leakAgreementPass = ...
    leakVoteCount>=2 & leakConsensusCorrect;

%% Strict support and novelty gate

supportPass = ...
    qualityTable.Eligible & ...
    qualityTable.PrototypeRadius<=3.0 & ...
    qualityTable.NearestRealRatio>=0.08 & ...
    qualityTable.NearestRealRatio<=2.5 & ...
    ~qualityTable.DuplicateLike & ...
    ~qualityTable.FarOutlier;

strictCandidate = ...
    leakAgreementPass & ...
    environmentConditionPass & ...
    topologyConditionPass & ...
    supportPass;

voteFraction = double(leakVoteCount)/3;

consensusQualityScore = ...
    0.25*voteFraction + ...
    0.20*qualityTable.LeakConfidence + ...
    0.10*double(environmentConditionPass) + ...
    0.10*double(topologyConditionPass) + ...
    0.15*qualityTable.PrototypeScore + ...
    0.10*qualityTable.SupportScore + ...
    0.10*qualityTable.QualityScore;

consensusQualityScore(~strictCandidate) = -Inf;

%% Per-cell capped selection without fallback

ConsensusSelected = false(height(qualityTable),1);
cellList = unique(qualityTable.CellKey,'stable');

for cellIndex = 1:numel(cellList)

    cellRows = find( ...
        qualityTable.CellKey==cellList(cellIndex));

    candidateRows = cellRows( ...
        strictCandidate(cellRows));

    if isempty(candidateRows)
        continue;
    end

    [~,order] = sort( ...
        consensusQualityScore(candidateRows), ...
        'descend');

    nKeep = min( ...
        cfg.v8bMaximumPerCell, ...
        numel(candidateRows));

    ConsensusSelected( ...
        candidateRows(order(1:nKeep))) = true;
end

%% Selected-subset audit

selectedRows = find(ConsensusSelected);

if isempty(selectedRows)
    consensusGatePassed=false;
    save(cfg.v8bSelectedFile,'consensusGatePassed','qualityTable');
    return;
end

selectedTargetLeak = targetLeak(selectedRows);
selectedTargetEnvironment = ...
    targetEnvironment(selectedRows);
selectedTargetTopology = targetTopology(selectedRows);

selectedConsensusPrediction = ...
    predictedConsensus(selectedRows);

selectedRBF = predictedRBF(selectedRows);
selectedLinear = predictedLinear(selectedRows);
selectedKNN = predictedKNN(selectedRows);

consensusLeakMetrics = auditMetrics( ...
    selectedTargetLeak, ...
    selectedConsensusPrediction, ...
    leakClasses);

rbfLeakMetrics = auditMetrics( ...
    selectedTargetLeak,selectedRBF,leakClasses);

linearLeakMetrics = auditMetrics( ...
    selectedTargetLeak,selectedLinear, ...
    leakClasses);

knnLeakMetrics = auditMetrics( ...
    selectedTargetLeak,selectedKNN, ...
    leakClasses);

selectedTransientMask = ...
    selectedTargetEnvironment=="TRANSIENT_N";

steadyClasses = environmentClasses( ...
    environmentClasses~="TRANSIENT_N");

steadyEnvironmentMetrics = auditMetrics( ...
    selectedTargetEnvironment( ...
        ~selectedTransientMask), ...
    predictedEnvironment(selectedRows( ...
        ~selectedTransientMask)), ...
    steadyClasses);

topologyMetrics = auditMetrics( ...
    selectedTargetTopology, ...
    predictedTopology(selectedRows), ...
    topologyClasses);

selectedPerLeak = zeros(numel(leakClasses),1);

for leakIndex = 1:numel(leakClasses)
    selectedPerLeak(leakIndex) = sum( ...
        selectedTargetLeak== ...
        leakClasses(leakIndex));
end

representedCellCount = numel(unique( ...
    qualityTable.CellKey(selectedRows)));

medianPrototypeRadius = median( ...
    qualityTable.PrototypeRadius(selectedRows));

duplicateFraction = mean( ...
    qualityTable.DuplicateLike(selectedRows));

farOutlierFraction = mean( ...
    qualityTable.FarOutlier(selectedRows));

individualLeakAccuracy = [ ...
    rbfLeakMetrics.Accuracy, ...
    linearLeakMetrics.Accuracy, ...
    knnLeakMetrics.Accuracy];

consensusGatePassed = ...
    numel(selectedRows) >= ...
        cfg.v8bMinimumSelectedSamples && ...
    representedCellCount >= ...
        cfg.v8bMinimumRepresentedCells && ...
    all(selectedPerLeak >= ...
        cfg.v8bMinimumPerLeakClass) && ...
    consensusLeakMetrics.Accuracy >= ...
        cfg.v8bMinimumConsensusLeakAccuracy && ...
    consensusLeakMetrics.MinRecall >= ...
        cfg.v8bMinimumConsensusLeakRecall && ...
    all(individualLeakAccuracy >= ...
        cfg.v8bMinimumIndividualLeakAccuracy) && ...
    steadyEnvironmentMetrics.Accuracy >= ...
        cfg.v8bMinimumSteadyEnvironmentAccuracy && ...
    steadyEnvironmentMetrics.MinRecall >= ...
        cfg.v8bMinimumSteadyEnvironmentRecall && ...
    topologyMetrics.Accuracy >= ...
        cfg.v8bMinimumTopologyAccuracy && ...
    topologyMetrics.MinRecall >= ...
        cfg.v8bMinimumTopologyRecall && ...
    medianPrototypeRadius <= ...
        cfg.v8bMaximumMedianPrototypeRadius && ...
    duplicateFraction <= ...
        cfg.v8bMaximumDuplicateFraction && ...
    farOutlierFraction <= ...
        cfg.v8bMaximumFarOutlierFraction;

%% Save enriched table

qualityTable.PredictedLeakRBF = predictedRBF;
qualityTable.PredictedLeakLinear = predictedLinear;
qualityTable.PredictedLeakKNN = predictedKNN;
qualityTable.PredictedLeakConsensus = ...
    predictedConsensus;
qualityTable.LeakVoteCount = leakVoteCount;
qualityTable.PredictedEnvironmentV8b = ...
    predictedEnvironment;
qualityTable.PredictedTopologyV8b = ...
    predictedTopology;
qualityTable.StrictCandidate = strictCandidate;
qualityTable.ConsensusQualityScore = ...
    consensusQualityScore;
qualityTable.ConsensusSelected = ...
    ConsensusSelected;

selectedGenerated = ...
    GData.generatedPool(:,:,ConsensusSelected);

selectedFeatureZ = ...
    FGeneratedZ(ConsensusSelected,:);

selectedLeakIndex = ...
    GData.targetLeakPool(ConsensusSelected);

selectedEnvironmentIndex = ...
    GData.targetEnvironmentPool(ConsensusSelected);

selectedTopologyIndex = ...
    GData.targetTopologyPool(ConsensusSelected);

save(cfg.v8bSelectedFile, ...
    'qualityTable','ConsensusSelected', ...
    'selectedGenerated','selectedFeatureZ', ...
    'selectedLeakIndex', ...
    'selectedEnvironmentIndex', ...
    'selectedTopologyIndex', ...
    'consensusLeakMetrics','rbfLeakMetrics', ...
    'linearLeakMetrics','knnLeakMetrics', ...
    'steadyEnvironmentMetrics', ...
    'topologyMetrics','selectedPerLeak', ...
    'representedCellCount', ...
    'medianPrototypeRadius', ...
    'duplicateFraction','farOutlierFraction', ...
    'consensusGatePassed','rbfModel', ...
    'linearModel','knnModel', ...
    'linearFeatureIndex','cfg','-v7.3');

writetable(qualityTable, ...
    'A60_V8b_consensus_quality_scores.csv');

fprintf('\n===== A60 selected-subset audit =====\n');
fprintf('Strict candidates: %d/%d\n', ...
    sum(strictCandidate),height(qualityTable));
fprintf('Selected samples: %d/%d\n', ...
    numel(selectedRows),height(qualityTable));
fprintf('Represented cells: %d/40\n', ...
    representedCellCount);

for leakIndex = 1:numel(leakClasses)
    fprintf('Selected %s: %d\n', ...
        char(leakClasses(leakIndex)), ...
        selectedPerLeak(leakIndex));
end

fprintf('Consensus leak accuracy: %.4f\n', ...
    consensusLeakMetrics.Accuracy);
fprintf('Consensus leak minimum recall: %.4f\n', ...
    consensusLeakMetrics.MinRecall);
fprintf(['RBF/Linear/KNN leak accuracy: ' ...
    '%.4f / %.4f / %.4f\n'], ...
    rbfLeakMetrics.Accuracy, ...
    linearLeakMetrics.Accuracy, ...
    knnLeakMetrics.Accuracy);
fprintf('Steady-environment accuracy: %.4f\n', ...
    steadyEnvironmentMetrics.Accuracy);
fprintf('Steady-environment minimum recall: %.4f\n', ...
    steadyEnvironmentMetrics.MinRecall);
fprintf('Topology accuracy: %.4f\n', ...
    topologyMetrics.Accuracy);
fprintf('Topology minimum recall: %.4f\n', ...
    topologyMetrics.MinRecall);
fprintf('Median prototype radius: %.4f\n', ...
    medianPrototypeRadius);
fprintf(['Duplicate/far-outlier fraction: ' ...
    '%.4f / %.4f\n'], ...
    duplicateFraction,farOutlierFraction);
fprintf('Consensus gate passed: %d\n', ...
    consensusGatePassed);
fprintf('Saved: %s\n',cfg.v8bSelectedFile);

end

function model = localFitECOC( ...
    X,YText,classSet,kernelName,boxConstraint)

learner = templateSVM( ...
    'KernelFunction',char(kernelName), ...
    'KernelScale','auto', ...
    'BoxConstraint',boxConstraint, ...
    'Standardize',false);

model = fitcecoc( ...
    X,categorical(YText,classSet), ...
    'Learners',learner, ...
    'Coding','onevsone', ...
    'ClassNames',categorical( ...
        classSet,classSet));
end

function [prediction,voteCount] = ...
    localMajorityVote( ...
        predictionA,predictionB, ...
        predictionC,classes)

numSamples = numel(predictionA);
prediction = strings(numSamples,1);
voteCount = zeros(numSamples,1);

for sampleIndex = 1:numSamples

    votes = [ ...
        predictionA(sampleIndex), ...
        predictionB(sampleIndex), ...
        predictionC(sampleIndex)];

    counts = zeros(numel(classes),1);

    for classIndex = 1:numel(classes)
        counts(classIndex) = sum( ...
            votes==classes(classIndex));
    end

    [voteCount(sampleIndex),bestClass] = ...
        max(counts);

    prediction(sampleIndex) = ...
        classes(bestClass);
end
end

function result=finalEvaluation(cfg)
assert(isfile(cfg.preparedFile));
assert(isfile(cfg.referenceFile));
assert(isfile(cfg.v8bSelectedFile));

D = load(cfg.preparedFile);
R = load(cfg.referenceFile);
S = load(cfg.v8bSelectedFile);

reference = R.reference;
classes = string(D.leakClasses(:));

trainMask = logical(D.metadata.trainMask(:));
validationMask = logical( ...
    D.metadata.validationMask(:));
testMask = logical(D.metadata.testMask(:));

XValidation = single(D.X(:,:,validationMask));
YTrain = string(D.metadata.leakLabel(trainMask));
YValidation = string( ...
    D.metadata.leakLabel(validationMask));
validationRecordID = string( ...
    D.metadata.recordID(validationMask));

FTrainZ = reference.FTrainZ;

FValidation = [ ...
    extractFastFeatures(XValidation,cfg.commonFs), ...
    extractDomainInvariantFeatures( ...
        XValidation,cfg.commonFs)];

FValidationZ = localStandardize( ...
    FValidation,reference.FeatureMean, ...
    reference.FeatureStd);

%% Real-only validation search

realRanking = localFisherRanking( ...
    FTrainZ,YTrain,classes);

realCandidate = localValidationSearch( ...
    FTrainZ,YTrain,ones(numel(YTrain),1), ...
    FValidationZ,YValidation, ...
    validationRecordID,realRanking, ...
    classes,cfg);

realObjective = ...
    realCandidate.ValidationMetrics.MacroF1 + ...
    0.10*realCandidate.ValidationMetrics.MinF1;

%% Augmented validation search

trialRows = table();
bestAugmented = struct;
bestAugmentedObjective = -Inf;

if S.consensusGatePassed
FGeneratedZ = S.selectedFeatureZ;
YGenerated = string( ...
    S.qualityTable.LeakClass( ...
        S.ConsensusSelected));

qualityGenerated = ...
    S.qualityTable.ConsensusQualityScore( ...
        S.ConsensusSelected);

for fraction = cfg.v8bAugmentationFractions

    nUse = max(1,ceil( ...
        fraction*size(FGeneratedZ,1)));

    [~,qualityOrder] = sort( ...
        qualityGenerated,'descend');

    selectedRows = qualityOrder(1:nUse);

    generatedFeature = FGeneratedZ(selectedRows,:);
    generatedLabel = YGenerated(selectedRows);
    generatedQuality = qualityGenerated(selectedRows);

    finiteQuality = generatedQuality;
    finiteQuality(~isfinite(finiteQuality)) = 0;

    if max(finiteQuality)>min(finiteQuality)
        normalizedQuality = ...
            (finiteQuality-min(finiteQuality))/ ...
            (max(finiteQuality)-min(finiteQuality));
    else
        normalizedQuality = ones( ...
            size(finiteQuality));
    end

    for syntheticWeight = cfg.v8bSyntheticWeights

        XAugmented = [FTrainZ;generatedFeature];
        YAugmented = [YTrain;generatedLabel];

        sampleWeight = [ ...
            ones(numel(YTrain),1); ...
            syntheticWeight.*( ...
                0.5+0.5*normalizedQuality)];

        ranking = realRanking;
        candidate = localValidationSearch( ...
            XAugmented,YAugmented,sampleWeight, ...
            FValidationZ,YValidation, ...
            validationRecordID,ranking, ...
            classes,cfg);

        objective = ...
            candidate.ValidationMetrics.MacroF1 + ...
            0.10*candidate.ValidationMetrics.MinF1;

        row = table( ...
            fraction,syntheticWeight,nUse, ...
            candidate.ValidationMetrics.Accuracy, ...
            candidate.ValidationMetrics.MacroF1, ...
            candidate.ValidationMetrics.MinF1, ...
            objective, ...
            'VariableNames',{ ...
                'GeneratedFraction', ...
                'SyntheticWeight', ...
                'GeneratedCount', ...
                'ValidationAccuracy', ...
                'ValidationMacroF1', ...
                'ValidationMinF1', ...
                'Objective'});

        if isempty(trialRows)
            trialRows = row;
        else
            trialRows = [trialRows;row]; %#ok<AGROW>
        end

        if objective > bestAugmentedObjective
            bestAugmentedObjective = objective;
            bestAugmented = candidate;
            bestAugmented.GeneratedFraction = fraction;
            bestAugmented.SyntheticWeight = ...
                syntheticWeight;
            bestAugmented.GeneratedCount = nUse;
        end
    end
end

else
    warning('共识门控未通过，使用真实样本。');
end
augmentationAccepted = S.consensusGatePassed && ...
    bestAugmentedObjective > realObjective+0.005 && ...
    bestAugmented.ValidationMetrics.MinF1 >= ...
        realCandidate.ValidationMetrics.MinF1-0.02;

if augmentationAccepted
    selectedCandidate = bestAugmented;
    selectedMethod = ...
        "V8b_Consensus_Augmented";
else
    selectedCandidate = realCandidate;
    selectedMethod = "Real_Only_Fallback";
end

%% Test exactly once

XTest = single(D.X(:,:,testMask));

YTest = string(D.metadata.leakLabel(testMask));

testRecordID = string( ...
    D.metadata.recordID(testMask));

FTest = [ ...
    extractFastFeatures(XTest,cfg.commonFs), ...
    extractDomainInvariantFeatures( ...
        XTest,cfg.commonFs)];

FTestZ = localStandardize( ...
    FTest,reference.FeatureMean, ...
    reference.FeatureStd);

[testPrediction,testTruth] = localPredictEvents( ...
    selectedCandidate.Model, ...
    FTestZ(:,selectedCandidate.SelectedFeature), ...
    YTest,testRecordID,classes, ...
    selectedCandidate.Temperature);

testMetrics = auditMetrics( ...
    testTruth,testPrediction,classes);

fprintf('\n===== A61 validation decision =====\n');
fprintf(['Real-only validation Acc/MacroF1/MinF1: ' ...
    '%.4f / %.4f / %.4f\n'], ...
    realCandidate.ValidationMetrics.Accuracy, ...
    realCandidate.ValidationMetrics.MacroF1, ...
    realCandidate.ValidationMetrics.MinF1);
if S.consensusGatePassed
fprintf(['Best augmented validation Acc/MacroF1/MinF1: ' ...
    '%.4f / %.4f / %.4f\n'], ...
    bestAugmented.ValidationMetrics.Accuracy, ...
    bestAugmented.ValidationMetrics.MacroF1, ...
    bestAugmented.ValidationMetrics.MinF1);
end
fprintf('Augmentation accepted: %d\n', ...
    augmentationAccepted);
fprintf('Selected method: %s\n',selectedMethod);

fprintf('\n===== A61 final test =====\n');
fprintf('Test event Accuracy: %.4f\n', ...
    testMetrics.Accuracy);
fprintf('Test event Macro-F1: %.4f\n', ...
    testMetrics.MacroF1);
fprintf('Test event Min-F1: %.4f\n', ...
    testMetrics.MinF1);

save(cfg.v8bAugmentationFile, ...
    'realCandidate','bestAugmented', ...
    'selectedCandidate','testMetrics', ...
    'trialRows','augmentationAccepted', ...
    'selectedMethod','testPrediction','testTruth','classes','cfg','-v7.3');

result=struct('method',selectedMethod,'metrics',testMetrics,'classes',classes);
writetable(table(unique(testRecordID,'stable'),testTruth,testPrediction, ...
    VariableNames=["RecordID","Truth","Prediction"]),'test_events.csv');
if ~isempty(trialRows)
writetable(trialRows, ...
    'A61_V8b_augmentation_trials.csv');
end

fprintf('Saved: %s\n',cfg.v8bAugmentationFile);

end

function candidate = localValidationSearch( ...
    XTrain,YTrain,sampleWeight, ...
    XValidation,YValidation, ...
    validationRecordID,ranking,classes,cfg)

featureCounts = unique(min( ...
    cfg.featureCountCandidates,size(XTrain,2)));

bestObjective = -Inf;
candidate = struct;

for featureCount = featureCounts

    selectedFeature = ranking(1:featureCount);

    for boxConstraint = ...
            cfg.boxConstraintCandidates

        learner = templateSVM( ...
            'KernelFunction','rbf', ...
            'KernelScale','auto', ...
            'BoxConstraint',boxConstraint, ...
            'Standardize',false);

        model = fitcecoc( ...
            XTrain(:,selectedFeature), ...
            categorical(YTrain,classes), ...
            'Learners',learner, ...
            'Coding','onevsone', ...
            'ClassNames',categorical( ...
                classes,classes), ...
            'Weights',sampleWeight);

        for temperature = ...
                cfg.scoreTemperatureCandidates

            [prediction,truth] = localPredictEvents( ...
                model,XValidation(:,selectedFeature), ...
                YValidation,validationRecordID, ...
                classes,temperature);

            metrics = auditMetrics( ...
                truth,prediction,classes);

            objective = ...
                metrics.MacroF1 + ...
                0.10*metrics.MinF1;

            if objective > bestObjective
                bestObjective = objective;
                candidate.Model = model;
                candidate.SelectedFeature = ...
                    selectedFeature;
                candidate.Temperature = temperature;
                candidate.BoxConstraint = ...
                    boxConstraint;
                candidate.ValidationMetrics = metrics;
            end
        end
    end
end
end

function [prediction,truth] = localPredictEvents( ...
    model,X,Y,recordID,classes,temperature)

[~,scoreRaw] = predict(model,X);
modelClassNames = string(model.ClassNames(:));

score = zeros(size(scoreRaw,1),numel(classes));

for classIndex = 1:numel(classes)
    sourceIndex = find( ...
        modelClassNames==classes(classIndex),1);
    score(:,classIndex) = scoreRaw(:,sourceIndex);
end

score = score./temperature;
score = score-max(score,[],2);

probability = exp(score);
probability = probability./ ...
    max(sum(probability,2),eps);

recordList = unique(recordID,'stable');
prediction = strings(numel(recordList),1);
truth = strings(numel(recordList),1);

for recordIndex = 1:numel(recordList)

    mask = recordID==recordList(recordIndex);

    meanProbability = mean( ...
        probability(mask,:),1);

    [~,classIndex] = max(meanProbability);

    prediction(recordIndex) = classes(classIndex);
    labels=unique(Y(mask));
    assert(isscalar(labels),'记录内标签不一致。');
    truth(recordIndex)=labels;
end
end

function ranking = localFisherRanking(X,Y,classes)

score = zeros(1,size(X,2));
globalMean = mean(X,1);

for featureIndex = 1:size(X,2)

    between = 0;
    within = 0;

    for classIndex = 1:numel(classes)

        values = X(Y==classes(classIndex), ...
            featureIndex);

        if isempty(values)
            continue;
        end

        classMean = mean(values);

        between = between + numel(values)* ...
            (classMean-globalMean(featureIndex))^2;

        within = within + ...
            sum((values-classMean).^2);
    end

    score(featureIndex) = ...
        between/(within+1e-8);
end

[~,ranking] = sort(score,'descend');
end

function XZ = localStandardize(X,mu,sigma)
XZ = (X-mu)./sigma;
XZ = max(min(XZ,10),-10);
end

function [records,fileIndex] = discoverLeakRecords(cfg)
% DISCOVERLEAKRECORDS
% 跨 Accelerometer、Dynamic Pressure Sensor、Hydrophone 目录，
% 按“拓扑+泄漏类型+流量工况+噪声条件”组合实验记录。

d = dir(fullfile(cfg.dataRoot,"**","*"));
d = d(~[d.isdir]);

if isempty(d)
    error("数据目录中没有文件：%s",cfg.dataRoot);
end

paths = string(fullfile({d.folder},{d.name}))';
extMask = any(endsWith(lower(paths),lower(cfg.supportedExtensions)),2);
paths = paths(extMask);

n = numel(paths);
recognized = false(n,1);
topology = strings(n,1);
topologyCode = strings(n,1);
leak = strings(n,1);
flowCondition = strings(n,1);
noiseCondition = strings(n,1);
environment = strings(n,1);
sensor = strings(n,1);
modality = strings(n,1);
recordKey = strings(n,1);
extension = strings(n,1);

for i = 1:n
    info = parseLeakFileName(paths(i),cfg);
    recognized(i) = info.IsRecognized;
    topology(i) = info.Topology;
    topologyCode(i) = info.TopologyCode;
    leak(i) = info.Leak;
    flowCondition(i) = info.FlowCondition;
    noiseCondition(i) = info.NoiseCondition;
    environment(i) = info.Environment;
    sensor(i) = info.Sensor;
    modality(i) = info.Modality;
    recordKey(i) = info.RecordKey;
    extension(i) = info.Extension;
end

fileIndex = table(paths,recognized,topology,topologyCode,leak, ...
    flowCondition,noiseCondition,environment,sensor,modality, ...
    recordKey,extension, ...
    VariableNames=["FilePath","IsRecognized","Topology", ...
    "TopologyCode","Leak","FlowCondition","NoiseCondition", ...
    "Environment","Sensor","Modality","RecordKey","Extension"]);

fileIndex = fileIndex(fileIndex.IsRecognized,:);

if isempty(fileIndex)
    error(["未识别到符合命名规则的数据文件。程序预期类似：" ...
        "LO_OL_Transient_P1.csv 或 LO_OL_Transient_N_H1.raw"]);
end

keys = unique(fileIndex.RecordKey,"stable");
numRecords = numel(keys);

RecordID = strings(numRecords,1);
RecordKey = keys;
Leak = strings(numRecords,1);
FlowCondition = strings(numRecords,1);
NoiseCondition = strings(numRecords,1);
Environment = strings(numRecords,1);
Topology = strings(numRecords,1);
Files = cell(numRecords,1);
AvailableSensors = strings(numRecords,1);
MissingSensors = strings(numRecords,1);
IsComplete = false(numRecords,1);

for r = 1:numRecords
    rows = fileIndex(fileIndex.RecordKey==keys(r),:);
    Files{r} = rows;

    RecordID(r) = "REC_"+keys(r);
    Leak(r) = rows.Leak(1);
    FlowCondition(r) = rows.FlowCondition(1);
    NoiseCondition(r) = rows.NoiseCondition(1);
    Environment(r) = rows.Environment(1);
    Topology(r) = rows.Topology(1);

    found = strings(0,1);
    missing = strings(0,1);

    for token = cfg.sensorTokens
        if sensorAvailable(rows,token)
            found(end+1,1) = token; %#ok<AGROW>
        else
            missing(end+1,1) = token; %#ok<AGROW>
        end
    end

    AvailableSensors(r) = strjoin(found,",");
    MissingSensors(r) = strjoin(missing,",");
    IsComplete(r) = isempty(missing);
end

records = table(RecordID,RecordKey,Leak,FlowCondition, ...
    NoiseCondition,Environment,Topology,AvailableSensors, ...
    MissingSensors,IsComplete,Files);
end

function tf = sensorAvailable(rows,token)
token = upper(string(token));
tf = any(rows.Sensor==token);

if ~tf && startsWith(token,"H")
    tf = any(rows.Sensor=="HRAW") || ...
         any(rows.Modality=="HYDROPHONE" & rows.Sensor=="");
end
end

function info = parseLeakFileName(filePath,cfg)
% PARSELEAKFILENAME
% 精确解析公开实验管网数据集的文件名。
%
% 加速度/压力文件：
%   LO_OL_Transient_P1.csv
%   BR_CC_ND_A1.csv
%   LO_GL_0.47 LPS_P2.csv
%
% 水听器文件：
%   LO_OL_Transient_N_H1.raw
%   LO_OL_Transient_NN_H2.raw
%   BR_CC_ND_N_H1.raw
%   BR_CC_ND_NN_H2.raw
%
% 数据集的六种背景条件：
%   0.18_LPS_N
%   0.47_LPS_N
%   ND_N
%   ND_NN
%   TRANSIENT_N
%   TRANSIENT_NN
%
% 对加速度和动态压力文件，文件名没有写N/NN。
% 根据原实验设计，这些S1多传感器记录对应“有背景噪声 N”；
% NN条件是额外的水听器记录。

filePath = string(filePath);
[~,baseName,ext] = fileparts(filePath);
upperName = upper(strtrim(string(baseName)));

info = struct;
info.IsRecognized = false;
info.Topology = "";
info.TopologyCode = "";
info.Leak = "";
info.FlowCondition = "";
info.NoiseCondition = "";
info.Environment = "";
info.Sensor = "";
info.Modality = inferModality(filePath);
info.RecordKey = "";
info.FilePath = filePath;
info.Extension = lower(string(ext));

% 首先匹配带显式背景噪声标签的水听器文件：
% T_L_F_B_S#
tokens = regexp(char(upperName), ...
    '^(LO|BR)_(NL|OL|LC|CC|GL)_(.+)_(NN|N)_([APH]\d)$', ...
    'tokens','once');

if ~isempty(tokens)
    topologyCode = string(tokens{1});
    leak = string(tokens{2});
    flowRaw = string(tokens{3});
    noise = string(tokens{4});
    sensor = string(tokens{5});
else
    % 匹配加速度和压力文件：T_L_F_S#
    tokens = regexp(char(upperName), ...
        '^(LO|BR)_(NL|OL|LC|CC|GL)_(.+)_([APH]\d)$', ...
        'tokens','once');

    if isempty(tokens)
        % 兼容无H1/H2后缀的单个水听器RAW文件。
        tokens = regexp(char(upperName), ...
            '^(LO|BR)_(NL|OL|LC|CC|GL)_(.+)_(NN|N)$', ...
            'tokens','once');

        if isempty(tokens) || info.Modality~="HYDROPHONE"
            return;
        end

        topologyCode = string(tokens{1});
        leak = string(tokens{2});
        flowRaw = string(tokens{3});
        noise = string(tokens{4});
        sensor = "HRAW";
    else
        topologyCode = string(tokens{1});
        leak = string(tokens{2});
        flowRaw = string(tokens{3});
        sensor = string(tokens{4});

        % S1中的加速度/压力数据对应有背景噪声条件。
        noise = "N";
    end
end

flow = normalizeFlowCondition(flowRaw);

if topologyCode=="LO"
    topology = "LOOPED";
else
    topology = "BRANCHED";
end

environment = flow+"_"+noise;

info.IsRecognized = true;
info.Topology = topology;
info.TopologyCode = topologyCode;
info.Leak = leak;
info.FlowCondition = flow;
info.NoiseCondition = noise;
info.Environment = environment;
info.Sensor = sensor;
info.RecordKey = topologyCode+"_"+leak+"_"+environment;
end

function modality = inferModality(filePath)
text = upper(string(filePath));

if contains(text,"DYNAMIC PRESSURE") || contains(text,"PRESSURE SENSOR")
    modality = "PRESSURE";
elseif contains(text,"ACCELEROMETER")
    modality = "ACCELEROMETER";
elseif contains(text,"HYDROPHONE") || contains(text,"ACOUSTIC")
    modality = "HYDROPHONE";
else
    modality = "UNKNOWN";
end
end

function flow = normalizeFlowCondition(raw)
raw = upper(strtrim(string(raw)));
raw = replace(raw,["-"," "],"_");
raw = regexprep(raw,'_+','_');

if raw=="T" || contains(raw,"TRANSIENT")
    flow = "TRANSIENT";
elseif raw=="ND" || contains(raw,"NO_DEMAND") || contains(raw,"NORMAL_DEMAND")
    flow = "ND";
elseif contains(raw,"0.47")
    flow = "0.47_LPS";
elseif contains(raw,"0.18")
    flow = "0.18_LPS";
else
    flow = regexprep(raw,'[^A-Z0-9.]','_');
end
end

function [signals,fsUsed,fileUsed] = readMultimodalRecord(recordRow,cfg)
% READMULTIMODALRECORD
% recordRow 为 discoverLeakRecords 返回表中的一行。
% 程序跨不同模态目录读取同一拓扑、泄漏类型和工况的传感器信号。

if height(recordRow)~=1
    error("recordRow 必须是 records 表中的单行。");
end

rows = recordRow.Files{1};
numSensors = numel(cfg.sensorTokens);
signals = cell(1,numSensors);
fsOriginal = zeros(1,numSensors);
fileUsed = strings(1,numSensors);

for c = 1:numSensors
    token = upper(cfg.sensorTokens(c));
    [file,rawChannel] = selectSensorFile(rows,token,cfg);

    cfgLocal = cfg;
    if ~isempty(rawChannel)
        cfgLocal.rawChannelToUse = rawChannel;
    end

    [signals{c},fsOriginal(c)] = readSensorFile(file,token,cfgLocal);
    fileUsed(c) = file;
end

% 统一采样率
for c = 1:numSensors
    x = double(signals{c}(:));
    assert(all(isfinite(x)),'信号存在缺失值：%s',fileUsed(c));

    if isempty(x)
        error("%s 读取后为空。文件：%s",cfg.sensorTokens(c),fileUsed(c));
    end

    fs = fsOriginal(c);
    if abs(fs-cfg.commonFs)>1e-6
        [p,q] = rat(cfg.commonFs/fs,1e-8);
        x = resample(x,p,q);
    end

    signals{c} = x;
end

% 同一实验记录的多通道裁剪到相同长度
minLength = min(cellfun(@numel,signals));
for c = 1:numSensors
    signals{c} = signals{c}(1:minLength);
end

fsUsed = cfg.commonFs;
end

function [file,rawChannel] = selectSensorFile(rows,token,cfg)
rawChannel = [];

exact = rows(rows.Sensor==token,:);

if ~isempty(exact)
    % 同一传感器出现多个格式时，优先CSV/WAV/MAT，再选择RAW。
    priority = extensionPriority(exact.Extension);
    [~,order] = sort(priority);
    assert(nnz(priority==min(priority))==1,'同一工况存在重复采集，无法唯一匹配 %s。',token);
    exact = exact(order,:);
    file = exact.FilePath(1);
    return;
end

% 兼容一个RAW文件包含H1/H2双通道的水听器目录。
if startsWith(token,"H")
    rawRows = rows(rows.Modality=="HYDROPHONE" & ...
        (rows.Sensor=="HRAW" | rows.Sensor==""),:);

    if ~isempty(rawRows)
        assert(height(rawRows)==1,'水听器文件匹配不唯一。');
        file = rawRows.FilePath(1);
        sensorNumber = str2double(extractAfter(token,1));
        if isnan(sensorNumber)
            sensorNumber = 1;
        end
        rawChannel = min(max(1,sensorNumber),cfg.rawNumChannels);
        return;
    end
end

error("记录 %s 缺少传感器 %s。",rows.RecordKey(1),token);
end

function p = extensionPriority(ext)
p = zeros(numel(ext),1);
for i = 1:numel(ext)
    switch lower(ext(i))
        case ".csv"
            p(i) = 1;
        case ".wav"
            p(i) = 2;
        case ".mat"
            p(i) = 3;
        case ".txt"
            p(i) = 4;
        case ".dat"
            p(i) = 5;
        otherwise
            p(i) = 6;
    end
end
end

function [x,fs] = readSensorFile(file,token,cfg)
% READSENSORFILE 读取CSV、WAV、MAT、TXT、DAT和RAW。

file = string(file);
token = upper(string(token));
[~,~,ext] = fileparts(file);
ext = lower(string(ext));

if isfield(cfg.defaultFs,char(token))
    fs = cfg.defaultFs.(char(token));
elseif startsWith(token,"H")
    fs = 8000;
else
    fs = cfg.commonFs;
end

switch ext
    case {".csv",".txt",".dat"}
        M = readmatrix(file);
        M = M(:,any(isfinite(M),1));

        if isempty(M)
            error("文件无有效数值：%s",file);
        end

        if size(M,2)>=2
            % 判断第一列是否为时间轴
            t = M(:,1);
            finiteT = isfinite(t);
            timeDetected = false;

            if nnz(finiteT)>10
                t2 = t(finiteT);
                dt = diff(t2);
                if ~isempty(dt) && all(dt>0)
                    candidateFs = 1/median(dt);
                    if isfinite(candidateFs) && candidateFs>1
                        fs = candidateFs;
                        timeDetected = true;
                    end
                end
            end

            if timeDetected
                candidate = M(:,2:end);
            else
                candidate = M;
            end

            candidate(~isfinite(candidate)) = 0;

            % 若文件中含多列信号，选择方差最大的有效列。
            columnStd = std(candidate,0,1);
            [~,bestColumn] = max(columnStd);
            x = candidate(:,bestColumn);
        else
            x = M(:,1);
        end

    case ".wav"
        [x,fs] = audioread(file);
        if size(x,2)>1
            if cfg.rawChannelToUse==0
                channelStd = std(x,0,1);
                [~,channel] = max(channelStd);
            else
                channel = min(max(1,cfg.rawChannelToUse),size(x,2));
            end
            x = x(:,channel);
        end

    case ".mat"
        S = load(file);
        names = fieldnames(S);
        x = [];

        for i = 1:numel(names)
            value = S.(names{i});
            if isnumeric(value) && isvector(value)
                x = value(:);
                break;
            end
        end

        if isempty(x)
            error("MAT文件中未找到数值向量：%s",file);
        end

    case ".raw"
        fid = fopen(file,"rb");
        if fid<0
            error("无法打开RAW文件：%s",file);
        end
        cleaner = onCleanup(@() fclose(fid)); %#ok<NASGU>

        switch lower(cfg.rawDataType)
            case "int16"
                raw = fread(fid,Inf,"int16=>double");
            case "int24"
                raw = readInt24(fid);
            case "single"
                raw = fread(fid,Inf,"single=>double");
            case "double"
                raw = fread(fid,Inf,"double=>double");
            otherwise
                error("不支持的RAW格式：%s",cfg.rawDataType);
        end

        nChannels = max(1,cfg.rawNumChannels);
        validLength = floor(numel(raw)/nChannels)*nChannels;

        if validLength==0
            error("RAW文件为空或通道配置错误：%s",file);
        end

        raw = reshape(raw(1:validLength),nChannels,[])';
        if cfg.rawChannelToUse==0
            channelStd = std(raw,0,1);
            channelRange = max(raw,[],1)-min(raw,[],1);
            channelScore = channelStd.*(channelRange>0);
            [~,channel] = max(channelScore);
        else
            channel = min(max(1,cfg.rawChannelToUse),nChannels);
        end
        x = raw(:,channel);
        if std(x)<1e-10
            error("Selected RAW channel is constant: %s",file);
        end

    otherwise
        error("不支持的文件格式：%s",ext);
end

x = double(x(:));
end

function x = readInt24(fid)
bytes = fread(fid,Inf,"uint8=>uint8");
n = floor(numel(bytes)/3);
bytes = reshape(bytes(1:3*n),3,n);

value = double(bytes(1,:)) + ...
        256*double(bytes(2,:)) + ...
        65536*double(bytes(3,:));

negative = value>=2^23;
value(negative) = value(negative)-2^24;
x = value(:);
end

function F = extractFastFeatures(X,fs)
% X: [T × C × N]
% 输出时域、频域及跨模态相关特征。

T = size(X,1);
C = size(X,2);
N = size(X,3);
numBands = 8;
numPairs = C*(C-1)/2;
numFeatures = C*(6+numBands) + numPairs*3;
F = zeros(N,numFeatures);

for n = 1:N
    feat = [];
    x = double(X(:,:,n));

    for c = 1:C
        xc = x(:,c);
        rmsv = sqrt(mean(xc.^2));
        stdv = std(xc);
        kurtv = kurtosis(xc);
        skewv = skewness(xc);
        crest = max(abs(xc))/(rmsv+eps);

        P = abs(fft(xc)).^2;
        P = P(2:floor(T/2));
        freq = (1:numel(P))'*(fs/T);
        centroid = sum(freq.*P)/(sum(P)+eps);

        edges = round(linspace(1,numel(P)+1,numBands+1));
        bandEnergy = zeros(1,numBands);
        for b = 1:numBands
            idx = edges(b):edges(b+1)-1;
            bandEnergy(b) = sum(P(idx))/(sum(P)+eps);
        end

        feat = [feat,rmsv,stdv,kurtv,skewv,crest,centroid,bandEnergy]; %#ok<AGROW>
    end

    for i = 1:C-1
        for j = i+1:C
            r = corrcoef(x(:,i),x(:,j));
            corrv = r(1,2);

            [cxy,lags] = xcorr(x(:,i),x(:,j), ...
                min(200,T-1),"coeff");
            [peak,idx] = max(abs(cxy));
            lag = lags(idx);

            feat = [feat,corrv,peak,lag]; %#ok<AGROW>
        end
    end

    feat(~isfinite(feat))=0;
    F(n,:) = feat;
end
end

function F = extractDomainInvariantFeatures(X,fs)
% extractDomainInvariantFeatures
% Domain-robust multimodal features for A1/P1/H1 signals.
%
% Input
%   X  : time x channel x sample
%   fs : sampling frequency
%
% Output
%   F  : sample x 75
%
% The feature vector contains robustly normalized time/frequency shape
% statistics plus cross-modal relations. Raw amplitude is retained only
% through logarithmic robust-scale features.

assert(ndims(X) == 3, ...
    'X must have shape time x channel x sample.');

[numTime,numChannels,numSamples] = size(X);

assert(numChannels == 3, ...
    'Expected exactly three modalities/channels.');

assert(numTime >= 32, ...
    'Signal length is too short.');

featuresPerChannel = 22;
crossFeatureCount = 9;
featureCount = ...
    featuresPerChannel*numChannels + crossFeatureCount;

F = zeros(numSamples,featureCount);

frequency = ...
    (0:floor(numTime/2))'*(fs/numTime);

nyquist = fs/2;

bandEdges = [ ...
    0, ...
    0.10, ...
    0.20, ...
    0.35, ...
    0.50, ...
    1.00]*nyquist;

pairIndex = [1 2;1 3;2 3];

for sampleIndex = 1:numSamples

    channelFeature = zeros( ...
        numChannels,featuresPerChannel);

    robustSignal = zeros(numTime,numChannels);
    rawLogRMS = zeros(numChannels,1);
    normalizedCentroid = zeros(numChannels,1);

    for channelIndex = 1:numChannels

        xRaw = double(X(:,channelIndex,sampleIndex));
        xRaw(~isfinite(xRaw)) = 0;

        robustCenter = median(xRaw);
        robustScale = ...
            1.4826*median(abs(xRaw-robustCenter));

        if robustScale < 1e-10
            robustScale = std(xRaw);
        end

        if robustScale < 1e-10
            robustScale = 1;
        end

        x = (xRaw-robustCenter)./robustScale;
        x = max(min(x,20),-20);

        robustSignal(:,channelIndex) = x;

        xMean = mean(x);
        xCentered = x-xMean;
        xStd = sqrt(mean(xCentered.^2))+eps;
        xRMS = sqrt(mean(x.^2));
        xMeanAbs = mean(abs(x));
        xPeak = max(abs(x));
        crestFactor = xPeak/(xRMS+eps);

        skewnessValue = ...
            mean(xCentered.^3)/(xStd^3+eps);

        kurtosisValue = ...
            mean(xCentered.^4)/(xStd^4+eps);

        zeroCrossingRate = ...
            mean(x(1:end-1).*x(2:end) < 0);

        lineLength = ...
            mean(abs(diff(x)));

        lagOneCorrelation = ...
            sum(xCentered(1:end-1).*xCentered(2:end))/ ...
            (sqrt(sum(xCentered(1:end-1).^2))* ...
             sqrt(sum(xCentered(2:end).^2))+eps);

        spectrum = abs(fft(x)).^2;
        spectrum = spectrum(1:numel(frequency));
        spectrum = spectrum./(sum(spectrum)+eps);

        spectralCentroid = ...
            sum(frequency.*spectrum);

        spectralSpread = sqrt( ...
            sum(((frequency-spectralCentroid).^2).*spectrum));

        spectralEntropy = ...
            -sum(spectrum.*log(spectrum+eps))/ ...
            log(numel(spectrum));

        [~,dominantIndex] = max(spectrum);
        dominantFrequency = frequency(dominantIndex);

        bandRatio = zeros(1,5);

        for bandIndex = 1:5

            if bandIndex < 5
                bandMask = ...
                    frequency >= bandEdges(bandIndex) & ...
                    frequency < bandEdges(bandIndex+1);
            else
                bandMask = ...
                    frequency >= bandEdges(bandIndex) & ...
                    frequency <= bandEdges(bandIndex+1);
            end

            bandRatio(bandIndex) = ...
                sum(spectrum(bandMask));
        end

        rawLogRMS(channelIndex) = ...
            log(sqrt(mean(xRaw.^2))+eps);

        rawLogScale = log(robustScale+eps);

        normalizedCentroid(channelIndex) = ...
            spectralCentroid/(nyquist+eps);

        channelFeature(channelIndex,:) = [ ...
            xMean, ...
            xStd, ...
            xRMS, ...
            xMeanAbs, ...
            xPeak, ...
            crestFactor, ...
            skewnessValue, ...
            kurtosisValue, ...
            zeroCrossingRate, ...
            lineLength, ...
            lagOneCorrelation, ...
            spectralCentroid/(nyquist+eps), ...
            spectralSpread/(nyquist+eps), ...
            spectralEntropy, ...
            dominantFrequency/(nyquist+eps), ...
            bandRatio, ...
            rawLogRMS(channelIndex), ...
            rawLogScale];
    end

    crossCorrelation = zeros(1,3);
    logRMSRatio = zeros(1,3);
    centroidDifference = zeros(1,3);

    for pairNumber = 1:3

        firstChannel = pairIndex(pairNumber,1);
        secondChannel = pairIndex(pairNumber,2);

        x1 = robustSignal(:,firstChannel);
        x2 = robustSignal(:,secondChannel);

        x1 = x1-mean(x1);
        x2 = x2-mean(x2);

        crossCorrelation(pairNumber) = ...
            sum(x1.*x2)/( ...
            sqrt(sum(x1.^2))*sqrt(sum(x2.^2))+eps);

        logRMSRatio(pairNumber) = ...
            rawLogRMS(firstChannel)- ...
            rawLogRMS(secondChannel);

        centroidDifference(pairNumber) = ...
            normalizedCentroid(firstChannel)- ...
            normalizedCentroid(secondChannel);
    end

    F(sampleIndex,:) = [ ...
        reshape(channelFeature',1,[]), ...
        crossCorrelation, ...
        logRMSRatio, ...
        centroidDifference];
end

F(~isfinite(F)) = 0;

end

function [ZGenerated,anchorInformation] = ...
    generateLocalManifoldLatentsV8( ...
        ZAll,trainIndex,metadata, ...
        leakClasses,environmentClasses, ...
        topologyClasses,samplesPerCell, ...
        anchorRetention,jitterScale, ...
        dirichletAlpha,localPCARank)
% Generate standardized latent samples inside each exact condition cell.
%
% Each synthetic latent is:
%
%   retention * primary anchor
%   + (1-retention) * barycentric mixture of two partner anchors
%   + bounded local-PCA tangent perturbation.
%
% All anchors and PCA statistics come from REAL TRAINING LATENTS ONLY.

K = numel(leakClasses);
E = numel(environmentClasses);
G = numel(topologyClasses);

latentLength = size(ZAll,1);
latentChannels = size(ZAll,3);
latentDimension = latentLength*latentChannels;

totalSamples = K*E*G*samplesPerCell;

ZGenerated = zeros( ...
    latentLength,1,latentChannels, ...
    totalSamples,'single');

PrimaryAnchorIndex = zeros(totalSamples,1);
PartnerAnchorIndex1 = zeros(totalSamples,1);
PartnerAnchorIndex2 = zeros(totalSamples,1);
PrimaryWeight = zeros(totalSamples,1);
PartnerWeight1 = zeros(totalSamples,1);
PartnerWeight2 = zeros(totalSamples,1);
JitterNorm = zeros(totalSamples,1);

targetLeakIndex = zeros(totalSamples,1);
targetEnvironmentIndex = zeros(totalSamples,1);
targetTopologyIndex = zeros(totalSamples,1);

trainLeak = string( ...
    metadata.leakLabel(trainIndex));

trainEnvironment = string( ...
    metadata.environmentLabel(trainIndex));

trainTopology = string( ...
    metadata.topologyLabel(trainIndex));

writeIndex = 0;

for leakIndex = 1:K
    for environmentIndex = 1:E
        for topologyIndex = 1:G

            mask = ...
                trainLeak == leakClasses(leakIndex) & ...
                trainEnvironment == ...
                    environmentClasses(environmentIndex) & ...
                trainTopology == ...
                    topologyClasses(topologyIndex);

            cellDataIndex = trainIndex(mask);

            assert(numel(cellDataIndex)>=3, ...
                'At least three real anchors are required per cell.');

            cellLatent = ZAll(:,:,:,cellDataIndex);
            cellMatrix = reshape( ...
                permute(cellLatent,[4 1 2 3]), ...
                numel(cellDataIndex),latentDimension);

            cellMean = mean(cellMatrix,1);
            centered = cellMatrix-cellMean;

            [~,S,V] = svd(centered,'econ');

            maximumRank = min([ ...
                localPCARank, ...
                numel(cellDataIndex)-1, ...
                size(V,2)]);

            directions = V(:,1:maximumRank);

            singularValue = diag( ...
                S(1:maximumRank,1:maximumRank));

            componentStd = singularValue/ ...
                sqrt(max(numel(cellDataIndex)-1,1));

            positiveComponent = ...
                componentStd(componentStd>1e-8);

            if isempty(positiveComponent)
                componentCap = 1;
            else
                componentCap = ...
                    2*median(positiveComponent);
            end

            componentStd = min( ...
                componentStd,componentCap);

            realPairDistance = pdist( ...
                cellMatrix,'euclidean');

            positivePairDistance = ...
                realPairDistance(realPairDistance>1e-8);

            if isempty(positivePairDistance)
                typicalPairDistance = 1;
            else
                typicalPairDistance = ...
                    median(positivePairDistance);
            end

            for syntheticIndex = 1:samplesPerCell

                chosenLocal = randperm( ...
                    numel(cellDataIndex),3);

                primaryLocal = chosenLocal(1);
                partnerLocal = chosenLocal(2:3);

                gammaWeight = randg( ...
                    dirichletAlpha,2,1);

                partnerWeight = ...
                    gammaWeight/sum(gammaWeight);

                baseLatent = ...
                    anchorRetention.* ...
                    cellMatrix(primaryLocal,:) + ...
                    (1-anchorRetention).*( ...
                        partnerWeight(1).* ...
                            cellMatrix(partnerLocal(1),:) + ...
                        partnerWeight(2).* ...
                            cellMatrix(partnerLocal(2),:));

                coefficient = randn( ...
                    1,maximumRank).* ...
                    (componentStd(:)').*jitterScale;

                tangentPerturbation = ...
                    coefficient*directions';

                perturbationNorm = norm( ...
                    tangentPerturbation);

                maximumPerturbationNorm = ...
                    0.35*typicalPairDistance;

                if perturbationNorm > ...
                        maximumPerturbationNorm

                    tangentPerturbation = ...
                        tangentPerturbation.*( ...
                        maximumPerturbationNorm/ ...
                        perturbationNorm);

                    perturbationNorm = ...
                        maximumPerturbationNorm;
                end

                generatedVector = ...
                    baseLatent+tangentPerturbation;

                generatedVector = max(min( ...
                    generatedVector,8),-8);

                writeIndex = writeIndex+1;

                ZGenerated(:,:,:,writeIndex) = ...
                    reshape(single(generatedVector), ...
                    latentLength,1,latentChannels);

                PrimaryAnchorIndex(writeIndex) = ...
                    cellDataIndex(primaryLocal);

                PartnerAnchorIndex1(writeIndex) = ...
                    cellDataIndex(partnerLocal(1));

                PartnerAnchorIndex2(writeIndex) = ...
                    cellDataIndex(partnerLocal(2));

                PrimaryWeight(writeIndex) = ...
                    anchorRetention;

                PartnerWeight1(writeIndex) = ...
                    (1-anchorRetention)*partnerWeight(1);

                PartnerWeight2(writeIndex) = ...
                    (1-anchorRetention)*partnerWeight(2);

                JitterNorm(writeIndex) = ...
                    perturbationNorm;

                targetLeakIndex(writeIndex) = ...
                    leakIndex;

                targetEnvironmentIndex(writeIndex) = ...
                    environmentIndex;

                targetTopologyIndex(writeIndex) = ...
                    topologyIndex;
            end
        end
    end
end

anchorInformation = table( ...
    (1:totalSamples)', ...
    targetLeakIndex,targetEnvironmentIndex, ...
    targetTopologyIndex, ...
    PrimaryAnchorIndex,PartnerAnchorIndex1, ...
    PartnerAnchorIndex2,PrimaryWeight, ...
    PartnerWeight1,PartnerWeight2,JitterNorm, ...
    'VariableNames',{ ...
        'GlobalIndex','LeakIndex', ...
        'EnvironmentIndex','TopologyIndex', ...
        'PrimaryAnchorIndex', ...
        'PartnerAnchorIndex1', ...
        'PartnerAnchorIndex2','PrimaryWeight', ...
        'PartnerWeight1','PartnerWeight2', ...
        'JitterNorm'});
end

function [encoder,decoder,latentLength] = ...
    buildRealManifoldAutoencoderV7( ...
        signalLength,numChannels,cfg)
% Deterministic real-manifold convolutional autoencoder.
%
% No skip connection bypasses the latent representation.

assert(mod(signalLength,16)==0, ...
    'Signal length must be divisible by 16.');

F = cfg.aeBaseFilters;
ZC = cfg.latentChannels;
G = cfg.aeGroupCount;
latentLength = signalLength/16;

encoderLayers = [
    imageInputLayer([signalLength 1 numChannels], ...
        'Normalization','none','Name','ae_input')

    convolution2dLayer([11 1],F, ...
        'Stride',[2 1],'Padding','same', ...
        'Name','ae_enc1_conv')
    groupNormalizationLayer(G,'Name','ae_enc1_gn')
    leakyReluLayer(0.1,'Name','ae_enc1_act')

    convolution2dLayer([9 1],2*F, ...
        'Stride',[2 1],'Padding','same', ...
        'Name','ae_enc2_conv')
    groupNormalizationLayer(G,'Name','ae_enc2_gn')
    leakyReluLayer(0.1,'Name','ae_enc2_act')

    convolution2dLayer([7 1],3*F, ...
        'Stride',[2 1],'Padding','same', ...
        'Name','ae_enc3_conv')
    groupNormalizationLayer(G,'Name','ae_enc3_gn')
    leakyReluLayer(0.1,'Name','ae_enc3_act')

    convolution2dLayer([5 1],4*F, ...
        'Stride',[2 1],'Padding','same', ...
        'Name','ae_enc4_conv')
    groupNormalizationLayer(G,'Name','ae_enc4_gn')
    leakyReluLayer(0.1,'Name','ae_enc4_act')

    convolution2dLayer([3 1],ZC, ...
        'Padding','same','Name','latent_out')
    ];

decoderLayers = [
    imageInputLayer([latentLength 1 ZC], ...
        'Normalization','none','Name','latent_input')

    convolution2dLayer([3 1],4*F, ...
        'Padding','same','Name','ae_dec0_conv')
    groupNormalizationLayer(G,'Name','ae_dec0_gn')
    leakyReluLayer(0.1,'Name','ae_dec0_act')

    transposedConv2dLayer([4 1],3*F, ...
        'Stride',[2 1],'Cropping','same', ...
        'Name','ae_dec1_up')
    groupNormalizationLayer(G,'Name','ae_dec1_gn')
    leakyReluLayer(0.1,'Name','ae_dec1_act')

    transposedConv2dLayer([4 1],2*F, ...
        'Stride',[2 1],'Cropping','same', ...
        'Name','ae_dec2_up')
    groupNormalizationLayer(G,'Name','ae_dec2_gn')
    leakyReluLayer(0.1,'Name','ae_dec2_act')

    transposedConv2dLayer([4 1],F, ...
        'Stride',[2 1],'Cropping','same', ...
        'Name','ae_dec3_up')
    groupNormalizationLayer(G,'Name','ae_dec3_gn')
    leakyReluLayer(0.1,'Name','ae_dec3_act')

    transposedConv2dLayer([4 1],F, ...
        'Stride',[2 1],'Cropping','same', ...
        'Name','ae_dec4_up')
    groupNormalizationLayer(G,'Name','ae_dec4_gn')
    leakyReluLayer(0.1,'Name','ae_dec4_act')

    convolution2dLayer([9 1],numChannels, ...
        'Padding','same','Name','reconstruction_out')
    ];

encoder = dlnetwork(layerGraph(encoderLayers));
decoder = dlnetwork(layerGraph(decoderLayers));
end

function [losses,encoderState,decoderState] = ...
    computeAutoencoderLossV7(encoder,decoder,dlX,cfg)
% Real-manifold autoencoder loss.
%
% IMPORTANT:
%   This version contains no FFT operation in the differentiated graph.
%   MATLAB does not support propagating complex-valued gradients back
%   through dlconv in this network. The spectral term is therefore replaced
%   by a fully real-valued multiscale frequency proxy.

[Z,encoderState] = forward(encoder,dlX);
[XHat,decoderState] = forward(decoder,Z);

%% Time-domain reconstruction
timeLoss = mean((XHat-dlX).^2,'all');

%% First-difference reconstruction
differenceHat = XHat(2:end,:,:,:) - ...
    XHat(1:end-1,:,:,:);

differenceReal = dlX(2:end,:,:,:) - ...
    dlX(1:end-1,:,:,:);

differenceLoss = mean( ...
    (differenceHat-differenceReal).^2,'all');

%% Real-valued multiscale frequency proxy
%
% This term captures low-frequency shape, band-limited changes and
% high-frequency energy without creating complex dlarray values.
spectrumLoss = localRealMultiscaleSpectrumLoss( ...
    XHat,dlX);

%% Cross-modal physical consistency
[physicsCorrelation,physicsDifference] = ...
    pcmmPhysicsTimeProxyV7(XHat,dlX);

%% Channel moment consistency
momentHat = pcmmMomentDescriptorV7(XHat);
momentReal = pcmmMomentDescriptorV7(dlX);

momentLoss = mean( ...
    (momentHat-momentReal).^2,'all');

%% Latent regularization
ZRaw = stripdims(Z);

latentMean = mean(mean(mean( ...
    ZRaw,1),2),4);

latentVariance = mean(mean(mean( ...
    (ZRaw-latentMean).^2,1),2),4);

latentRegularization = ...
    mean(latentMean.^2,'all') + ...
    mean((sqrt(latentVariance+1e-5)-1).^2,'all');

%% Total loss
totalLoss = ...
    cfg.lambdaAETime*timeLoss + ...
    cfg.lambdaAEDifference*differenceLoss + ...
    cfg.lambdaAESpectrum*spectrumLoss + ...
    cfg.lambdaAEPhysics*( ...
        physicsCorrelation+physicsDifference) + ...
    cfg.lambdaAEMoment*momentLoss + ...
    cfg.lambdaAELatentRegularization* ...
        latentRegularization;

losses = struct;
losses.Total = totalLoss;
losses.Time = timeLoss;
losses.Difference = differenceLoss;
losses.Spectrum = spectrumLoss;
losses.Physics = ...
    physicsCorrelation+physicsDifference;
losses.Moment = momentLoss;
losses.LatentRegularization = ...
    latentRegularization;
end

function lossValue = localRealMultiscaleSpectrumLoss( ...
    XHat,XReal)
% Fully real-valued spectral proxy.
%
% For every scale:
%   1. block-average low-frequency representation;
%   2. first-difference band representation;
%   3. second-difference high-frequency representation;
%   4. RMS-energy consistency.
%
% All operations are real-valued reshape/mean/subtraction/square.

predicted = stripdims(XHat);
target = stripdims(XReal);

signalLength = size(predicted,1);
numChannels = size(predicted,3);
batchSize = size(predicted,4);

scaleList = [2 4 8 16 32];
scaleList = scaleList( ...
    mod(signalLength,scaleList)==0);

lossAccumulator = 0;
termCount = 0;

for scale = scaleList

    reducedLength = signalLength/scale;

    predictedBlocks = reshape( ...
        predicted, ...
        scale,reducedLength,1, ...
        numChannels,batchSize);

    targetBlocks = reshape( ...
        target, ...
        scale,reducedLength,1, ...
        numChannels,batchSize);

    predictedLow = squeeze(mean( ...
        predictedBlocks,1));

    targetLow = squeeze(mean( ...
        targetBlocks,1));

    % Restore a stable 4-D layout: reducedLength x 1 x C x B.
    predictedLow = reshape( ...
        predictedLow,reducedLength,1, ...
        numChannels,batchSize);

    targetLow = reshape( ...
        targetLow,reducedLength,1, ...
        numChannels,batchSize);

    lowLoss = mean( ...
        (predictedLow-targetLow).^2,'all');

    predictedBand = ...
        predictedLow(2:end,:,:,:) - ...
        predictedLow(1:end-1,:,:,:);

    targetBand = ...
        targetLow(2:end,:,:,:) - ...
        targetLow(1:end-1,:,:,:);

    bandLoss = mean( ...
        (predictedBand-targetBand).^2,'all');

    if reducedLength >= 3

        predictedHigh = ...
            predictedLow(3:end,:,:,:) - ...
            2.*predictedLow(2:end-1,:,:,:) + ...
            predictedLow(1:end-2,:,:,:);

        targetHigh = ...
            targetLow(3:end,:,:,:) - ...
            2.*targetLow(2:end-1,:,:,:) + ...
            targetLow(1:end-2,:,:,:);

        highLoss = mean( ...
            (predictedHigh-targetHigh).^2,'all');
    else
        highLoss = 0;
    end

    predictedEnergy = sqrt( ...
        mean(predictedBand.^2,1)+1e-5);

    targetEnergy = sqrt( ...
        mean(targetBand.^2,1)+1e-5);

    energyLoss = mean( ...
        (log(predictedEnergy+1e-5)- ...
         log(targetEnergy+1e-5)).^2,'all');

    scaleWeight = 1/sqrt(single(scale));

    lossAccumulator = lossAccumulator + ...
        scaleWeight.*( ...
            0.35*lowLoss + ...
            0.30*bandLoss + ...
            0.20*highLoss + ...
            0.15*energyLoss);

    termCount = termCount+scaleWeight;
end

% Native-resolution high-frequency consistency.
predictedDifference = ...
    predicted(2:end,:,:,:) - ...
    predicted(1:end-1,:,:,:);

targetDifference = ...
    target(2:end,:,:,:) - ...
    target(1:end-1,:,:,:);

predictedNativeEnergy = sqrt( ...
    mean(predictedDifference.^2,1)+1e-5);

targetNativeEnergy = sqrt( ...
    mean(targetDifference.^2,1)+1e-5);

nativeEnergyLoss = mean( ...
    (log(predictedNativeEnergy+1e-5)- ...
     log(targetNativeEnergy+1e-5)).^2,'all');

lossValue = ...
    lossAccumulator/max(termCount,1e-6) + ...
    0.20*nativeEnergyLoss;
end

function [encoderGradients,decoderGradients, ...
          encoderState,decoderState,losses] = ...
    modelGradientsAutoencoderV7( ...
        encoder,decoder,dlX,cfg)

[losses,encoderState,decoderState] = ...
    computeAutoencoderLossV7( ...
        encoder,decoder,dlX,cfg);

[encoderGradients,decoderGradients] = ...
    dlgradient(losses.Total, ...
        encoder.Learnables,decoder.Learnables);
end

function normValue = pcmmGlobalL2NormV7(gradients)
% Global L2 norm over a dlnetwork gradient table.

sumSquares = 0;

for rowIndex = 1:size(gradients,1)
    gradientValue = gradients.Value{rowIndex};

    if isempty(gradientValue)
        continue;
    end

    sumSquares = sumSquares + ...
        sum(gradientValue.^2,'all');
end

normValue = sqrt(double(gather( ...
    extractdata(sumSquares))));
end

function descriptor = pcmmMomentDescriptorV7(X)
% Differentiable waveform descriptor:
% mean, log(std), log(first-difference RMS) per channel.

U = stripdims(X);
channelCount = size(U,3);
featureCell = cell(3*channelCount,1);
writeIndex = 0;

for channelIndex = 1:channelCount

    signal = U(:,:,channelIndex,:);
    signalMean = mean(signal,1);
    centered = signal-signalMean;

    signalStd = sqrt(mean(centered.^2,1)+1e-5);

    difference = signal(2:end,:,:,:) - ...
        signal(1:end-1,:,:,:);

    differenceRMS = sqrt( ...
        mean(difference.^2,1)+1e-5);

    writeIndex = writeIndex+1;
    featureCell{writeIndex} = ...
        reshape(signalMean,1,[]);

    writeIndex = writeIndex+1;
    featureCell{writeIndex} = ...
        reshape(log(signalStd+1e-5),1,[]);

    writeIndex = writeIndex+1;
    featureCell{writeIndex} = ...
        reshape(log(differenceRMS+1e-5),1,[]);
end

descriptor = cat(1,featureCell{:});
end

function [lossCorrelation,lossDifference] = ...
    pcmmPhysicsTimeProxyV7(xPred,xReal)
% Cross-modal time-domain physical consistency proxy.

Xp = stripdims(xPred);
Xr = stripdims(xReal);

T = size(Xp,1);
C = size(Xp,3);
scales = unique([1 2 4 max(1,floor(T/64))]);
epsilon = 1e-6;

correlationLoss = 0;
differenceLoss = 0;
count = 0;

for scale = scales

    P = Xp(1:scale:end,:,:,:);
    R = Xr(1:scale:end,:,:,:);

    dP = P(2:end,:,:,:)-P(1:end-1,:,:,:);
    dR = R(2:end,:,:,:)-R(1:end-1,:,:,:);

    for channelA = 1:C-1
        for channelB = channelA+1:C

            pa = P(:,:,channelA,:);
            pb = P(:,:,channelB,:);
            ra = R(:,:,channelA,:);
            rb = R(:,:,channelB,:);

            cp = sum(pa.*pb,1)./sqrt( ...
                sum(pa.^2,1).*sum(pb.^2,1)+epsilon);

            cr = sum(ra.*rb,1)./sqrt( ...
                sum(ra.^2,1).*sum(rb.^2,1)+epsilon);

            correlationLoss = correlationLoss + ...
                mean((cp-cr).^2,'all');

            dpa = dP(:,:,channelA,:);
            dpb = dP(:,:,channelB,:);
            dra = dR(:,:,channelA,:);
            drb = dR(:,:,channelB,:);

            dpCorrelation = sum(dpa.*dpb,1)./sqrt( ...
                sum(dpa.^2,1).*sum(dpb.^2,1)+epsilon);

            drCorrelation = sum(dra.*drb,1)./sqrt( ...
                sum(dra.^2,1).*sum(drb.^2,1)+epsilon);

            differenceLoss = differenceLoss + ...
                mean((dpCorrelation-drCorrelation).^2,'all');

            count = count+1;
        end
    end
end

lossCorrelation = correlationLoss/max(count,1);
lossDifference = differenceLoss/max(count,1);
end

function metrics = evaluateAutoencoderV7( ...
    encoder,decoder,X,batchSize,executionEnvironment)
% Autoencoder reconstruction audit.

[XHat,~] = reconstructBatchesV7( ...
    encoder,decoder,X,batchSize,executionEnvironment);

error = double(XHat)-double(X);

metrics = struct;
metrics.NRMSE = sqrt(mean(error(:).^2))/ ...
    (sqrt(mean(double(X(:)).^2))+1e-8);

numChannels = size(X,2);
metrics.ChannelNRMSE = zeros(numChannels,1);
metrics.ChannelCorrelation = zeros(numChannels,1);

for channelIndex = 1:numChannels

    realValue = double(X(:,channelIndex,:));
    reconstructedValue = double( ...
        XHat(:,channelIndex,:));

    realVector = realValue(:);
    reconstructedVector = reconstructedValue(:);

    metrics.ChannelNRMSE(channelIndex) = ...
        sqrt(mean((realVector- ...
        reconstructedVector).^2))/ ...
        (sqrt(mean(realVector.^2))+1e-8);

    realVector = realVector-mean(realVector);
    reconstructedVector = ...
        reconstructedVector- ...
        mean(reconstructedVector);

    metrics.ChannelCorrelation(channelIndex) = ...
        sum(realVector.*reconstructedVector)/ ...
        (sqrt(sum(realVector.^2)* ...
        sum(reconstructedVector.^2))+1e-12);
end

metrics.MeanCorrelation = mean( ...
    metrics.ChannelCorrelation);

XFFT = fft(double(X),[],1);
XHatFFT = fft(double(XHat),[],1);
positiveBins = 2:floor(size(X,1)/2);

realSpectrum = log( ...
    abs(XFFT(positiveBins,:,:))+1e-4);

reconstructedSpectrum = log( ...
    abs(XHatFFT(positiveBins,:,:))+1e-4);

metrics.LogSpectrumMSE = mean( ...
    (realSpectrum(:)- ...
    reconstructedSpectrum(:)).^2);
end

function [XReconstructed,Z] = reconstructBatchesV7( ...
    encoder,decoder,X,batchSize,executionEnvironment)
% Encode and reconstruct T-by-C-by-N data.

signalLength = size(X,1);
numChannels = size(X,2);
numSamples = size(X,3);

XReconstructed = zeros(size(X),'single');
Z = [];

for batchStart = 1:batchSize:numSamples

    rows = batchStart:min( ...
        batchStart+batchSize-1,numSamples);

    B = numel(rows);

    XBatch = reshape(single(X(:,:,rows)), ...
        signalLength,1,numChannels,B);

    dlX = dlarray(XBatch,'SSCB');

    if executionEnvironment=="gpu"
        dlX = gpuArray(dlX);
    end

    dlZ = predict(encoder,dlX);
    dlXHat = predict(decoder,dlZ);

    XHat = gather(extractdata( ...
        stripdims(dlXHat)));

    ZBatch = gather(extractdata( ...
        stripdims(dlZ)));

    XReconstructed(:,:,rows) = ...
        reshape(single(XHat), ...
        signalLength,numChannels,B);

    if isempty(Z)
        Z = zeros(size(ZBatch,1),1, ...
            size(ZBatch,3),numSamples,'single');
    end

    Z(:,:,:,rows) = single(ZBatch);
end
end

function X = decodeStandardizedLatentV7( ...
    decoder,ZStandardized,latentMean,latentStd, ...
    batchSize,executionEnvironment)
% Unstandardize latent samples and decode to T-by-C-by-N waveforms.

ZRaw = ZStandardized.*latentStd + latentMean;

numSamples = size(ZRaw,4);
X = [];

for batchStart = 1:batchSize:numSamples

    rows = batchStart:min( ...
        batchStart+batchSize-1,numSamples);

    dlZ = dlarray(single(ZRaw(:,:,:,rows)),'SSCB');

    if executionEnvironment=="gpu"
        dlZ = gpuArray(dlZ);
    end

    dlX = predict(decoder,dlZ);

    XBatch = gather(extractdata( ...
        stripdims(dlX)));

    if isempty(X)
        X = zeros(size(XBatch,1), ...
            size(XBatch,3),numSamples,'single');
    end

    X(:,:,rows) = reshape(single(XBatch), ...
        size(XBatch,1),size(XBatch,3), ...
        numel(rows));
end
end

function reference = buildIndependentReferenceV7(D,cfg)
% Build a completely independent reference using REAL TRAINING DATA ONLY.

trainMask = logical(D.metadata.trainMask(:));

XTrain = single(D.X(:,:,trainMask));

leakTrain = string( ...
    D.metadata.leakLabel(trainMask));

environmentTrain = string( ...
    D.metadata.environmentLabel(trainMask));

topologyTrain = string( ...
    D.metadata.topologyLabel(trainMask));

leakClasses = string(D.leakClasses(:));
environmentClasses = string( ...
    D.environmentClasses(:));
topologyClasses = string( ...
    D.topologyClasses(:));

FTrain = [ ...
    extractFastFeatures(XTrain,cfg.commonFs), ...
    extractDomainInvariantFeatures( ...
        XTrain,cfg.commonFs)];

featureMean = mean(FTrain,1);
featureStd = std(FTrain,0,1);

positiveStd = featureStd(featureStd>1e-10);

if isempty(positiveStd)
    standardDeviationFloor = 1e-6;
else
    standardDeviationFloor = max( ...
        median(positiveStd)*1e-3,1e-6);
end

featureStd = max( ...
    featureStd,standardDeviationFloor);

FTrainZ = (FTrain-featureMean)./featureStd;
FTrainZ = max(min(FTrainZ,10),-10);

leakModel = localFitClassifier( ...
    FTrainZ,leakTrain,leakClasses);

environmentModel = localFitClassifier( ...
    FTrainZ,environmentTrain,environmentClasses);

topologyModel = localFitClassifier( ...
    FTrainZ,topologyTrain,topologyClasses);

cellKeyTrain = ...
    leakTrain+"__"+environmentTrain+"__"+topologyTrain;

cellList = unique(cellKeyTrain,'stable');
cellStats = struct;

for cellIndex = 1:numel(cellList)

    currentKey = cellList(cellIndex);
    realCell = FTrainZ(cellKeyTrain==currentKey,:);

    cellMean = mean(realCell,1);
    cellScale = std(realCell,0,1);

    positiveScale = cellScale(cellScale>1e-6);

    if isempty(positiveScale)
        scaleFloor = 0.10;
    else
        scaleFloor = max( ...
            median(positiveScale)*0.10,0.10);
    end

    cellScale = max(cellScale,scaleFloor);

    realRadius = sqrt(mean( ...
        ((realCell-cellMean)./cellScale).^2,2));

    distanceMatrix = pdist2( ...
        realCell,realCell,'euclidean');

    distanceMatrix( ...
        1:size(distanceMatrix,1)+1:end) = Inf;

    nearestDistance = min(distanceMatrix,[],2);

    cellStats(cellIndex).Key = currentKey;
    cellStats(cellIndex).Mean = cellMean;
    cellStats(cellIndex).Scale = cellScale;
    cellStats(cellIndex).MedianRadius = ...
        max(median(realRadius),0.25);
    cellStats(cellIndex).MedianNearestDistance = ...
        max(median(nearestDistance),1e-6);
    cellStats(cellIndex).FTrain = realCell;
end

reference = struct;
reference.FeatureMean = featureMean;
reference.FeatureStd = featureStd;
reference.FTrainZ = FTrainZ;
reference.LeakTrain = leakTrain;
reference.EnvironmentTrain = environmentTrain;
reference.TopologyTrain = topologyTrain;
reference.LeakClasses = leakClasses;
reference.EnvironmentClasses = environmentClasses;
reference.TopologyClasses = topologyClasses;
reference.LeakModel = leakModel;
reference.EnvironmentModel = environmentModel;
reference.TopologyModel = topologyModel;
reference.CellList = cellList;
reference.CellStats = cellStats;
end

function model = localFitClassifier(X,YText,classSet)

YText = string(YText(:));
classSet = string(classSet(:));
Y = categorical(YText,classSet);

weights = zeros(numel(YText),1);

for classIndex = 1:numel(classSet)
    mask = YText==classSet(classIndex);
    weights(mask) = numel(YText)/( ...
        numel(classSet)*sum(mask));
end

if numel(classSet)==2

    model = fitcsvm( ...
        X,Y,'KernelFunction','rbf', ...
        'KernelScale','auto', ...
        'BoxConstraint',1, ...
        'Standardize',false, ...
        'ClassNames',categorical( ...
            classSet,classSet), ...
        'Weights',weights);
else
    learner = templateSVM( ...
        'KernelFunction','rbf', ...
        'KernelScale','auto', ...
        'BoxConstraint',1, ...
        'Standardize',false);

    model = fitcecoc( ...
        X,Y,'Learners',learner, ...
        'Coding','onevsone', ...
        'ClassNames',categorical( ...
            classSet,classSet), ...
        'Weights',weights);
end
end

function result = evaluateGeneratedIndependentV7( ...
    XGenerated,targetLeakIndex, ...
    targetEnvironmentIndex,targetTopologyIndex, ...
    reference,cfg)
% Independent generated-data audit using real-trained feature SVMs.

leakClasses = reference.LeakClasses;
environmentClasses = reference.EnvironmentClasses;
topologyClasses = reference.TopologyClasses;

targetLeak = leakClasses(targetLeakIndex(:));
targetEnvironment = ...
    environmentClasses(targetEnvironmentIndex(:));
targetTopology = ...
    topologyClasses(targetTopologyIndex(:));

FGenerated = [ ...
    extractFastFeatures(XGenerated,cfg.commonFs), ...
    extractDomainInvariantFeatures( ...
        XGenerated,cfg.commonFs)];

FGeneratedZ = ...
    (FGenerated-reference.FeatureMean)./ ...
    reference.FeatureStd;

FGeneratedZ = max(min(FGeneratedZ,10),-10);

[leakPrediction,leakConfidence] = ...
    localPredictTargetConfidence( ...
        reference.LeakModel,FGeneratedZ, ...
        targetLeak);

[environmentPrediction,environmentConfidence] = ...
    localPredictTargetConfidence( ...
        reference.EnvironmentModel,FGeneratedZ, ...
        targetEnvironment);

[topologyPrediction,topologyConfidence] = ...
    localPredictTargetConfidence( ...
        reference.TopologyModel,FGeneratedZ, ...
        targetTopology);

cellKey = ...
    targetLeak+"__"+ ...
    targetEnvironment+"__"+targetTopology;

numSamples = size(FGeneratedZ,1);

prototypeRadius = zeros(numSamples,1);
nearestRealRatio = zeros(numSamples,1);
prototypeScore = zeros(numSamples,1);
supportScore = zeros(numSamples,1);
duplicateLike = false(numSamples,1);
farOutlier = false(numSamples,1);

for sampleIndex = 1:numSamples

    cellIndex = find( ...
        reference.CellList == ...
        cellKey(sampleIndex),1,'first');

    assert(~isempty(cellIndex), ...
        'Missing real reference cell.');

    stats = reference.CellStats(cellIndex);

    normalizedDifference = ...
        (FGeneratedZ(sampleIndex,:)- ...
        stats.Mean)./stats.Scale;

    rawRadius = sqrt(mean( ...
        normalizedDifference.^2));

    prototypeRadius(sampleIndex) = ...
        rawRadius/stats.MedianRadius;

    distance = pdist2( ...
        FGeneratedZ(sampleIndex,:), ...
        stats.FTrain,'euclidean');

    nearestDistance = min(distance);

    nearestRealRatio(sampleIndex) = ...
        nearestDistance/ ...
        stats.MedianNearestDistance;

    prototypeScore(sampleIndex) = ...
        exp(-0.5*prototypeRadius(sampleIndex)^2);

    supportScore(sampleIndex) = ...
        exp(-abs(log( ...
        nearestRealRatio(sampleIndex)+1e-6)));

    duplicateLike(sampleIndex) = ...
        nearestRealRatio(sampleIndex)<0.05;

    farOutlier(sampleIndex) = ...
        nearestRealRatio(sampleIndex)>3 || ...
        prototypeRadius(sampleIndex)>4;
end

environmentConfidenceForQuality = ...
    environmentConfidence;

environmentConfidenceForQuality( ...
    targetEnvironment=="TRANSIENT_N") = 0.50;

qualityScore = ...
    0.40*leakConfidence + ...
    0.10*environmentConfidenceForQuality + ...
    0.15*topologyConfidence + ...
    0.20*prototypeScore + ...
    0.15*supportScore;

qualityScore = min(max(qualityScore,0),1);

leakMetrics = auditMetrics( ...
    targetLeak,leakPrediction,leakClasses);

steadyMask = ...
    targetEnvironment~="TRANSIENT_N";

steadyClasses = environmentClasses( ...
    environmentClasses~="TRANSIENT_N");

steadyEnvironmentMetrics = auditMetrics( ...
    targetEnvironment(steadyMask), ...
    environmentPrediction(steadyMask), ...
    steadyClasses);

topologyMetrics = auditMetrics( ...
    targetTopology,topologyPrediction, ...
    topologyClasses);

eligible = ...
    ~duplicateLike & ...
    ~farOutlier & ...
    prototypeRadius<=3;

gatePassed = ...
    leakMetrics.Accuracy >= ...
        cfg.minimumIndependentLeakAccuracy && ...
    leakMetrics.MinRecall >= ...
        cfg.minimumIndependentLeakRecall && ...
    steadyEnvironmentMetrics.Accuracy >= ...
        cfg.minimumIndependentSteadyEnvironmentAccuracy && ...
    steadyEnvironmentMetrics.MinRecall >= ...
        cfg.minimumIndependentSteadyEnvironmentRecall && ...
    topologyMetrics.Accuracy >= ...
        cfg.minimumIndependentTopologyAccuracy && ...
    topologyMetrics.MinRecall >= ...
        cfg.minimumIndependentTopologyRecall && ...
    median(prototypeRadius) <= ...
        cfg.maximumMedianPrototypeRadius && ...
    mean(farOutlier) <= ...
        cfg.maximumFarOutlierFraction && ...
    mean(duplicateLike) <= ...
        cfg.maximumDuplicateLikeFraction && ...
    numel(unique(leakPrediction)) == ...
        numel(leakClasses);

qualityTable = table( ...
    (1:numSamples)',targetLeak,targetEnvironment, ...
    targetTopology,cellKey, ...
    leakPrediction,environmentPrediction, ...
    topologyPrediction,leakConfidence, ...
    environmentConfidence,topologyConfidence, ...
    prototypeRadius,nearestRealRatio, ...
    prototypeScore,supportScore, ...
    duplicateLike,farOutlier,eligible, ...
    qualityScore, ...
    'VariableNames',{ ...
        'GlobalIndex','LeakClass','Environment', ...
        'Topology','CellKey','PredictedLeak', ...
        'PredictedEnvironment', ...
        'PredictedTopology','LeakConfidence', ...
        'EnvironmentConfidence', ...
        'TopologyConfidence','PrototypeRadius', ...
        'NearestRealRatio','PrototypeScore', ...
        'SupportScore','DuplicateLike', ...
        'FarOutlier','Eligible', ...
        'QualityScore'});

compositeScore = ...
    0.40*leakMetrics.Accuracy + ...
    0.12*steadyEnvironmentMetrics.Accuracy + ...
    0.15*topologyMetrics.Accuracy + ...
    0.13*leakMetrics.MinRecall + ...
    0.10*steadyEnvironmentMetrics.MinRecall + ...
    0.10*topologyMetrics.MinRecall - ...
    0.03*median(prototypeRadius) - ...
    0.10*mean(farOutlier);

result = struct;
result.LeakMetrics = leakMetrics;
result.SteadyEnvironmentMetrics = ...
    steadyEnvironmentMetrics;
result.TopologyMetrics = topologyMetrics;
result.QualityTable = qualityTable;
result.FGenerated = FGenerated;
result.FGeneratedZ = FGeneratedZ;
result.MedianPrototypeRadius = ...
    median(prototypeRadius);
result.FarOutlierFraction = mean(farOutlier);
result.DuplicateLikeFraction = ...
    mean(duplicateLike);
result.EligibleFraction = mean(eligible);
result.CompositeScore = compositeScore;
result.GatePassed = gatePassed;
end

function [predictionText,targetConfidence] = ...
    localPredictTargetConfidence(model,X,targetText)

[prediction,score] = predict(model,X);
predictionText = string(prediction);

classOrder = string(model.ClassNames(:));

score(~isfinite(score)) = 0;
score = score-max(score,[],2);

probability = exp(score);
probability = probability./ ...
    max(sum(probability,2),eps);

targetConfidence = zeros(size(X,1),1);

for sampleIndex = 1:size(X,1)

    columnIndex = find( ...
        classOrder==targetText(sampleIndex), ...
        1,'first');

    assert(~isempty(columnIndex));

    targetConfidence(sampleIndex) = ...
        probability(sampleIndex,columnIndex);
end
end

function metrics = auditMetrics( ...
    trueText,predictedText,classSet)

classSet = string(classSet(:));
trueText = string(trueText(:));
predictedText = string(predictedText(:));

% 稳态被误判为瞬态时，仍计入该稳态类别的召回率分母。
[known,i]=ismember(trueText,classSet);
assert(all(known),'真实标签超出类别集合。');
[valid,j]=ismember(predictedText,classSet);
k=numel(classSet);
confusion=zeros(k,k);
support=zeros(k,1);
if any(valid)
    confusion=accumarray([i(valid),j(valid)],1,[k k]);
end
if ~isempty(i)
    support=accumarray(i,1,[k 1]);
end
predictedCount=sum(confusion,1)';
recall = diag(confusion)./max(support,1);
precision = diag(confusion)./ ...
    max(predictedCount,1);

f1 = 2.*precision.*recall./ ...
    max(precision+recall,eps);

metrics = struct;
metrics.Accuracy = nnz(trueText==predictedText)/max(1,numel(trueText));
metrics.BalancedAccuracy = mean(recall);
metrics.MinRecall = min(recall);
metrics.MacroF1 = mean(f1);
metrics.MinF1 = min(f1);
metrics.Recall = recall;
metrics.Precision = precision;
metrics.F1 = f1;
metrics.ConfusionMatrix = confusion;
end
