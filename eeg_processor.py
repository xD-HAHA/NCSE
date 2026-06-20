import mne
from mne.time_frequency import EpochsTFRArray
import numpy as np
import os
from scipy import signal
from PyEMD import EMD
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')


class EEGProcessor:
    def __init__(self, data_dir, output_dir, config_path="config.yml"):
        self.data_dir = data_dir
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.config = self._load_config(config_path)
        self.segment_length = self.config['global']['segment_length']
        self.overlap = self.config['global']['overlap']
        
    def _load_config(self, config_path):
        import yaml
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)

    def _segment_data(self, raw):
        epochs = mne.make_fixed_length_epochs(
            raw, 
            duration=self.segment_length, 
            preload=True,
            overlap=self.overlap,
            verbose=False
        )
        return epochs

    def process_folder(self):
        fif_files = [f for f in os.listdir(self.data_dir) if f.endswith('.fif')]
        
        for idx, fname in enumerate(fif_files, 1):
            seq_dir = self.output_dir
            
            self.idx = idx
            raw = mne.io.read_raw(os.path.join(self.data_dir, fname), preload=True)
            self.epochs = self._segment_data(raw)
            
            for i, epoch in enumerate(self.epochs):
                self.generate_spectrograms(i, f"{fname}_seg{i}", seq_dir)

    def generate_spectrograms(self, epoch_idx, prefix, seq_dir):
        current_epoch = self.epochs[epoch_idx]
        fs = self.epochs.info['sfreq']
        
        if self.config.get('multitaper', {}).get('enable', False):
            multitaper_dir = os.path.join(seq_dir, 'multitaper')
            os.makedirs(multitaper_dir, exist_ok=True)
            
            config = self.config['multitaper']
            freqs = np.logspace(*np.log10(config['freqs_range']), 
                              num=config['num_freqs'])
            n_cycles = config['n_cycles']
            time_bandwidth = config.get('time_bandwidth', 4.0)
            
            single_epoch = mne.EpochsArray(
                data=current_epoch.get_data(),
                info=self.epochs.info
            )
            
            tfr = single_epoch.compute_tfr(
                method="multitaper",
                freqs=freqs,
                n_cycles=n_cycles,
                time_bandwidth=time_bandwidth,
                return_itc=False,
                average=False,
                n_jobs=-1
            )
            
            avg_data = np.mean(tfr.data[0, :, :, :], axis=0)
            
            plt.figure(figsize=(10, 6))
            plt.imshow(avg_data,
                      aspect='auto',
                      origin='lower',
                      extent=[tfr.times[0], tfr.times[-1], freqs[0], freqs[-1]],
                      cmap='jet')
            plt.axis('off')
            
            plt.savefig(os.path.join(multitaper_dir, f"{self.idx}_{epoch_idx}_multitaper.png"),
                        bbox_inches='tight',
                        pad_inches=0)
            plt.close()

        
        if self.config.get('hht', {}).get('enable', False):
            hht_root_dir = os.path.join(seq_dir, 'hht')
            os.makedirs(hht_root_dir, exist_ok=True)
            
            data = current_epoch.get_data()
            if data.shape[0] == 1:
                data = data[0]
            
            all_ch_hht = []
            for ch_idx in range(data.shape[0]):
                emd = EMD()
                imfs = emd(data[ch_idx])
                
                all_freqs = []
                all_amps = []
                time_points_list = []
                
                for i, imf in enumerate(imfs):
                    analytic_signal = signal.hilbert(imf)
                    instantaneous_phase = np.unwrap(np.angle(analytic_signal))
                    instantaneous_frequency = (np.diff(instantaneous_phase) / 
                                             (2.0*np.pi) * fs)
                    instantaneous_amplitude = np.abs(analytic_signal)[:-1]
                    
                    current_time_points = np.arange(len(instantaneous_frequency))/fs
                    time_points_list.append(current_time_points)
                    all_freqs.append(instantaneous_frequency)
                    all_amps.append(instantaneous_amplitude)
                
                combined_freqs = np.concatenate(all_freqs)
                combined_amps = np.concatenate(all_amps)
                time_points = np.concatenate(time_points_list)
                
                n_bins = 200
                freq_bins = np.linspace(0, self.config['hht'].get('freq_range', [0, 50])[1], n_bins)
                time_bins = np.linspace(0, self.segment_length, n_bins)
                
                valid_mask = (combined_freqs >= 0) & (combined_freqs <= freq_bins[-1])
                hist, xedges, yedges = np.histogram2d(
                    time_points[valid_mask],
                    combined_freqs[valid_mask],
                    bins=[time_bins, freq_bins],
                    weights=combined_amps[valid_mask]
                )
                all_ch_hht.append(hist)
                
            avg_hht = np.mean(np.array(all_ch_hht), axis=0)
            plt.figure(figsize=(10, 6))
            plt.pcolormesh(xedges, yedges, avg_hht.T, cmap='jet')
            plt.ylim(self.config['hht'].get('freq_range', [0, 50]))
            
            plt.xticks([])
            plt.yticks([])
            plt.gca().set_xticklabels([])
            plt.gca().set_yticklabels([])
            plt.gca().axis('off')
            
            plt.savefig(os.path.join(hht_root_dir, f"{self.idx}_{epoch_idx}_hht.png"),
                        bbox_inches='tight',
                        pad_inches=0)
            plt.close()

        if self.config.get('morlet', {}).get('enable', False):
            morlet_dir = os.path.join(seq_dir, 'morlet')
            os.makedirs(morlet_dir, exist_ok=True)
            
            single_epoch = mne.EpochsArray(
                data=current_epoch.get_data(copy=False),
                info=self.epochs.info
            )
            
            config = self.config['morlet']
            freqs = np.logspace(*np.log10(config['freqs_range']), 
                              num=config['num_freqs'])
            n_cycles = config['n_cycles']
            
            tfr = single_epoch.compute_tfr(
                method="morlet", 
                freqs=freqs, 
                n_cycles=n_cycles, 
                return_itc=False, 
                average=False,
                n_jobs=-1
            )
            
            avg_data = np.mean(tfr.data[0, :, :, :], axis=0)
            
            plt.figure(figsize=(10, 6))
            plt.imshow(avg_data,
                      aspect='auto',
                      origin='lower',
                      extent=[tfr.times[0], tfr.times[-1], freqs[0], freqs[-1]],
                      cmap='jet')
            plt.axis('off')
            
            plt.savefig(os.path.join(morlet_dir, f"{self.idx}_{epoch_idx}_morlet.png"),
                       bbox_inches='tight',
                       pad_inches=0)
            plt.close()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='EEG Signal Processing Tool')
    parser.add_argument('--d', dest='data_dir', type=str, required=True,
                       help='Raw data directory path')
    parser.add_argument('--config', type=str, default="config.yml",
                       help='Config file path (default: config.yml)')
    
    args = parser.parse_args()
    
    output_dir = os.path.join(os.path.dirname(args.data_dir), f"{os.path.basename(args.data_dir)}_output")
    
    processor = EEGProcessor(
        data_dir=args.data_dir,
        output_dir=output_dir,
        config_path=args.config
    )
    processor.process_folder()