import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import binned_statistic
from matplotlib.lines import Line2D
from metrics import calc_match_scores, get_optimal_matching


plt.rcParams["text.usetex"] = True
plt.rcParams["figure.dpi"] = 300
plt.rcParams["font.size"] = 8
plt.rcParams['figure.constrained_layout.use'] = True


def plot_trk_metrics(data, match_metric="tmp", match_thresh=0.75, preds=["sudo", "sisp", "reco"]):
    true_pix_valid = data["sudo_pix_valid"]
    true_sct_valid = data["sudo_sct_valid"]
    true_valid = data["sudo_valid"]

    sudo_num_hits = data["sudo_pix_valid"].sum(-1) + data["sudo_sct_valid"].sum(-1)

    trk_qtys = [
        (r"Track $p_\mathrm{T}$", data["sudo_pt"], "log", np.geomspace(1, 3.5e3, 24)),
        (r"Track $z_0$", data["sudo_z0"], "linear", np.linspace(-0.1, 0.1, 24)),
        (r"Track $d_0$", data["sudo_d0"] * 1000, "linear", np.linspace(-0.1, 0.1, 24)),
        (r"Track $\eta$", data["sudo_eta"], "linear", None),
        (r"Track $\phi$", data["sudo_phi"], "linear", None),
        (r"ROI-Track $\Delta \eta$", data["sudo_deta"], "linear", np.linspace(-0.05, 0.05, 24)),
        (r"ROI-Track $\Delta \phi$", data["sudo_dphi"], "linear", np.linspace(-0.05, 0.05, 24)),
        (r"Track B-Hadron $p_\mathrm{T}$",  data["sudo_bhadpt"], "log", np.geomspace(100, 3.5e3, 24)),
        (r"Num Hits on Track", sudo_num_hits, "linear", np.arange(8, 18) + 0.5),
        ]

    colors = {"sudo": "black", "sisp": "red", "reco": "blue", "pred": "purple"}

    fig, ax = plt.subplots(nrows=2, ncols=len(trk_qtys))
    fig.set_size_inches(24, 3)

    for pred_idx, pred in enumerate(preds):
        pred_valid = data[f"{pred}_valid"]
        pred_pix_valid = data[f"{pred}_pix_valid"] * pred_valid.unsqueeze(-1)
        pred_sct_valid = data[f"{pred}_sct_valid"] * pred_valid.unsqueeze(-1)

        # IOU has indices ordered pred, true
        scores = calc_match_scores(pred_pix_valid, pred_sct_valid, pred_valid, true_pix_valid, true_sct_valid, true_valid, match_metric)
        
        # Calculate the optimal macthing
        pred_idx = get_optimal_matching(-scores)
        
        # Permute predictions under the optimal matching
        batch_size = data["sudo_valid"].shape[0]
        num_objects = data["sudo_valid"].shape[1]
        batch_idx = torch.arange(batch_size).unsqueeze(1).expand(-1, num_objects)
        trk_idx = torch.arange(num_objects).unsqueeze(0).expand(batch_size, -1)

        scores = scores[batch_idx,pred_idx]
        pred_valid = pred_valid[batch_idx,pred_idx]

        paired_scores = scores[batch_idx,trk_idx,trk_idx]

        paired = paired_scores >= match_thresh
        matched = scores >= match_thresh

        true_is_paired = paired & true_valid
        pred_is_paired = paired & pred_valid

        true_has_match = matched.any(-2)
        pred_has_match = matched.any(-1)

        trk_eff = true_is_paired[true_valid].float()

        for qty_idx, (qty_label, qty_value, qty_scale, qty_bins) in enumerate(trk_qtys):
            if qty_bins is None:
                if qty_scale == "linear":
                    qty_bins = np.linspace(np.nanmin(qty_value), np.nanmax(qty_value), 24)
                if qty_scale == "log":
                    qty_bins = np.geomspace(np.nanmin(qty_value), np.nanmax(qty_value), 24)

            bin_centres = (qty_bins[1:] + qty_bins[:-1]) / 2
            qty_value = qty_value[true_valid]

            #mean, _, _ = binned_statistic(qty_value, trk_eff, statistic="mean", bins=qty_bins)

            k, _, _ = binned_statistic(qty_value, trk_eff, statistic="sum", bins=qty_bins)
            n, _, _ = binned_statistic(qty_value, trk_eff, statistic="count", bins=qty_bins)

            freq_e = k / n

            # Bayesian error estimate with a U[0,1] prior
            freq_e_err = np.sqrt(freq_e * (1 - freq_e) / n)
            freq_e_err = np.sqrt(((k+1)*(k+2))/((n+2)*(n+3)) - ((k+1)/(n+2))**2)

            for bin_idx in range(len(qty_bins)-1):
                px = np.array([qty_bins[bin_idx], qty_bins[bin_idx+1]])
                py = np.array([freq_e[bin_idx], freq_e[bin_idx]])
                pe = np.array([freq_e_err[bin_idx], freq_e_err[bin_idx]])
                ax[0,qty_idx].plot(px, py, color=colors[pred], linewidth=1.0)
                ax[0,qty_idx].fill_between(px, py - pe, py + pe, color=colors[pred], alpha=0.1, ec="none")

            #ax[qty_idx].plot(bin_centres, k / n, label=pred.title(), color=color[pred],)
            #ax[qty_idx].fill_between(bin_centres, freq_e - freq_e_err, freq_e + freq_e_err, color=color[pred], alpha=0.1)

            ax[0,qty_idx].set_xscale(qty_scale)

            ax[1,qty_idx].hist(qty_value[true_has_match], bins=qty_bins, color=colors[pred], histtype="step")
            ax[1,qty_idx].hist(qty_value[~true_has_match], bins=qty_bins, color=colors[pred], histtype="step")


            if pred == "sudo":
                ax[1,qty_idx].hist(qty_value, bins=qty_bins, color=colors[pred], histtype="step")
                ax[1,qty_idx].set_xlabel(qty_label)
                ax[1,qty_idx].set_xscale(qty_scale)
                # ax[1,qty_idx].set_yscale("log")

            ax[0,qty_idx].grid(zorder=0, alpha=0.25, linestyle="--")
            ax[1,qty_idx].grid(zorder=0, alpha=0.25, linestyle="--")
    
    ax[0,0].set_ylabel("Track Efficiency")
    ax[1,0].set_ylabel("Count")
    return fig


def plot_roi_metrics(data, match_metric="tmp", match_thresh=0.5, preds=["sudo", "sisp", "reco"]):
    true_pix_valid = data["sudo_pix_valid"]
    true_sct_valid = data["sudo_sct_valid"]
    true_valid = data["sudo_valid"]

    sudo_bhadpt = data["sudo_bhadpt"]
    sudo_bhadpt[sudo_bhadpt <= 0] = np.nan

    roi_bhadpt = np.ma.masked_array(sudo_bhadpt, mask=~data["sudo_valid"]).mean(-1)
    roi_meanpt = np.ma.masked_array(data["sudo_pt"], mask=~data["sudo_valid"]).mean(-1)
    roi_sumpt = np.ma.masked_array(data["sudo_pt"], mask=~data["sudo_valid"]).sum(-1)
    roi_num_tracks = true_valid.sum(-1)
    roi_num_noise = ((~true_pix_valid).all(-2) & data["pix_valid"]).sum(-1) + ((~true_sct_valid).all(-2) & data["sct_valid"]).sum(-1)
    roi_num_shared_pix = (true_pix_valid.sum(-2) > 1).sum(-1)
    roi_num_hits = data["pix_valid"].sum(-1) + data["sct_valid"].sum(-1)

    roi_frac_noise_hits = roi_num_noise / roi_num_hits
    roi_frac_shared_pix = roi_num_shared_pix / data["pix_valid"].sum(-1)

    roi_qtys_bins = [
        (r"ROI $\eta$", data["roi_eta"], "linear"),
        (r"ROI $\phi$", data["roi_phi"], "linear"),
        # ("ROI Mean \n Track " + r"$p_\mathrm{T}$ (GeV)", roi_meanpt * 1000, np.logspace(0, 4, 12), "log"),
        ("ROI Total \n Track " + r"$p_\mathrm{T}$ (GeV)", roi_sumpt, "log"),
        ("ROI Energy (GeV)", data["roi_e"], "log"),
        #("ROI Mean \n B-Hadron " + r"$p_\mathrm{T}$ (GeV)", roi_bhadpt, "log"),
        (r"ROI Num Tracks", roi_num_tracks, "linear"),
        ("ROI Frac Noise Hits", roi_frac_noise_hits, "linear"),
        ("ROI Frac Shared \n Pixel Hits", roi_frac_shared_pix, "linear"),
    ]

    colors = {"sudo": "black", "sisp": "red", "reco": "blue", "pred": "purple"}

    fig, ax = plt.subplots(nrows=4, ncols=len(roi_qtys_bins) + 1)
    fig.set_size_inches(18, 6)

    fig_hist, ax_hist = plt.subplots(nrows=4, ncols=len(roi_qtys_bins) + 1)
    fig_hist.set_size_inches(18, 6)

    for pred_idx, pred in enumerate(preds):
        pred_valid = data[f"{pred}_valid"]
        pred_pix_valid = data[f"{pred}_pix_valid"] * pred_valid.unsqueeze(-1)
        pred_sct_valid = data[f"{pred}_sct_valid"] * pred_valid.unsqueeze(-1)
        

        # IOU has indices ordered pred, true
        scores = calc_match_scores(pred_pix_valid, pred_sct_valid, pred_valid, true_pix_valid, true_sct_valid, true_valid, match_metric)
        
        # Calculate the optimal macthing
        pred_idx = get_optimal_matching(-scores)
        
        # Permute predictions under the optimal matching
        batch_size = data["sudo_valid"].shape[0]
        num_objects = data["sudo_valid"].shape[1]
        batch_idx = torch.arange(batch_size).unsqueeze(1).expand(-1, num_objects)
        trk_idx = torch.arange(num_objects).unsqueeze(0).expand(batch_size, -1)

        scores = scores[batch_idx,pred_idx]
        pred_valid = pred_valid[batch_idx,pred_idx]

        paired_scores = scores[batch_idx,trk_idx,trk_idx]

        paired = paired_scores >= match_thresh
        matched = scores >= match_thresh

        true_is_paired = paired & true_valid
        pred_is_paired = paired & pred_valid

        true_has_match = matched.any(-2)
        pred_has_match = matched.any(-1)

        pred_is_duplicate = pred_has_match & (~pred_is_paired)
        pred_is_fake = (~pred_has_match) & pred_valid
        pred_is_bad = (pred_is_duplicate | pred_is_fake) & pred_valid
        
        true_num = true_valid.sum(-1)
        pred_num = pred_valid.sum(-1)
        
        true_num_paired = true_is_paired.sum(-1)
        pred_num_paired = pred_is_paired.sum(-1)

        roi_eff = true_num_paired / true_num
        roi_pur = pred_num_paired / pred_num

        roi_dup = pred_is_duplicate.sum(-1) / pred_num
        roi_fak = pred_is_fake.sum(-1) / pred_num
        roi_bad = pred_is_bad.sum(-1) / pred_num

        roi_eff = np.nan_to_num(roi_eff, nan=0.0, copy=True)
        roi_pur = np.nan_to_num(roi_pur, nan=0.0, copy=True)

        roi_dup = np.nan_to_num(roi_dup, nan=0.0, copy=True)
        roi_fak = np.nan_to_num(roi_fak, nan=0.0, copy=True)
        roi_bad = np.nan_to_num(roi_bad, nan=0.0, copy=True)


        for qty_idx, (qty_label, qty_value, qty_scale) in enumerate(roi_qtys_bins):
            if qty_scale == "linear":
                qty_bins = np.linspace(np.nanmin(qty_value), np.nanmax(qty_value), 24)
            if qty_scale == "log":
                qty_bins = np.geomspace(np.nanmin(qty_value), np.nanmax(qty_value), 24)

            bin_centres = (qty_bins[1:] + qty_bins[:-1]) / 2

            #mean, _, _ = binned_statistic(roi_phi, roi_eff, statistic="mean", bins=bins)
            metrics = [
                ("ROI Efficiency", roi_eff),
                #("ROI Purity", roi_pur),
                ("ROI Fake", roi_fak),
                #("ROI Bad", roi_bad),
                ("ROI Duplicate", roi_dup),
                ]

            for metric_idx, (metric_name, metric_value) in enumerate(metrics):
                k, _, _ = binned_statistic(qty_value, metric_value, statistic="sum", bins=qty_bins)
                n, _, _ = binned_statistic(qty_value, metric_value, statistic="count", bins=qty_bins)

                with np.errstate(divide='ignore',invalid='ignore'):
                    e = k / n
                    # e_err = np.sqrt(e * (1 - e) / n)
                    e_err = np.sqrt(((k+1)*(k+2))/((n+2)*(n+3)) - ((k+1)/(n+2))**2)

                    for bin_idx in range(len(qty_bins)-1):
                        px = np.array([qty_bins[bin_idx], qty_bins[bin_idx+1]])
                        py = np.array([e[bin_idx], e[bin_idx]])
                        pe = np.array([e_err[bin_idx], e_err[bin_idx]])
                        ax[metric_idx,qty_idx].plot(px, py, label=pred.title(), color=colors[pred], linewidth=1.0)
                        ax[metric_idx,qty_idx].fill_between(px, py - pe, py + pe, color=colors[pred], alpha=0.1, ec="none")

                #ax[metric_idx,qty_idx].set_xlabel(qty_label)
                if qty_idx == 0: ax[metric_idx,qty_idx].set_ylabel(metric_name)
                ax[metric_idx,qty_idx].set_xscale(qty_scale)

            if pred == "sudo":
                ax[-1,qty_idx].hist(qty_value, bins=qty_bins, histtype="step", color="black")
                ax[-1,qty_idx].set_xscale(qty_scale)
                ax[-1,qty_idx].set_xlabel(qty_label)
                # ax[-1,qty_idx].set_yscale("log")

        for metric_idx, (metric_name, metric_value) in enumerate(metrics):
            if pred != "sudo":
                ax[metric_idx,-1].hist(metric_value, color=colors[pred], histtype="step", bins=12)
                ax[metric_idx,-1].set_yscale("log")
                ax[metric_idx,-1].set_xlabel(metric_name)
                ax[metric_idx,-1].set_ylabel("Count")
    
    ax[-1,-1].axis("off")
    legend_elements = [Line2D([0], [0], color="none", label=pred, marker="o", markerfacecolor=color, markeredgecolor="none", markersize=4.0) for pred, color in colors.items()]
    ax[-1,-1].legend(handles=legend_elements, loc="lower left", fontsize=8, frameon=False, ncol=1, columnspacing=0.0)

    for row in ax:
        for ax_ in row:
            ax_.grid(zorder=0, alpha=0.25, linestyle="--")

    ax[-1,0].set_ylabel("Count")
            
    return fig


def plot_examples(data, num_examples=8, match_metric="tmp", match_thresh=0.5, preds=["sudo", "sisp", "reco"], 
                  x_coord="r", y_coord="dphi", x_order_coord="scaled_r", y_order_coord=None,):
    fig, ax = plt.subplots(nrows=len(preds), ncols=num_examples)
    fig.set_size_inches(24, 3 * len(preds))

    true_pix_valid = data["sudo_pix_valid"]
    true_sct_valid = data["sudo_sct_valid"]
    true_valid = data["sudo_valid"]    

    for pred_idx, pred in enumerate(preds):
        pred_pix_valid = data[f"{pred}_pix_valid"]
        pred_sct_valid = data[f"{pred}_sct_valid"]
        pred_valid = data[f"{pred}_valid"]

        match_score = calc_match_scores(pred_pix_valid, pred_sct_valid, pred_valid, true_pix_valid, true_sct_valid, true_valid, match_metric)
        matches = match_score  >= match_thresh

        true_has_match = matches.any(1) & true_valid
        pred_has_match = matches.any(2) & pred_valid
        
        true_num = true_valid.sum(-1)
        pred_num = pred_valid.sum(-1)
        
        true_num_matched = true_has_match.sum(-1)
        pred_num_matched = pred_has_match.sum(-1)

        roi_eff = true_num_matched / true_num
        roi_pur = pred_num_matched / pred_num

        for roi_idx in range(num_examples):
            pix_x = data[f"pix_{x_coord}"][roi_idx]
            sct_x = data[f"sct_{x_coord}"][roi_idx]

            pix_y = data[f"pix_{y_coord}"][roi_idx]
            sct_y = data[f"sct_{y_coord}"][roi_idx]

            roi_pix_valid = data["pix_valid"][roi_idx]
            roi_sct_valid = data["sct_valid"][roi_idx]

            ax[pred_idx,roi_idx].scatter(pix_x[roi_pix_valid], pix_y[roi_pix_valid], edgecolor="black", facecolor="none", marker="s", s=32)
            ax[pred_idx,roi_idx].scatter(sct_x[roi_sct_valid], sct_y[roi_sct_valid], edgecolor="black", facecolor="none", marker="o", s=32)

            title = f"{pred.upper()}, eff={roi_eff[roi_idx]:.2f}, pur={roi_pur[roi_idx]:.2f}\n"
            title += f"{true_num[roi_idx]} ({true_num_matched[roi_idx]}) true (matched)\n"
            title += f"{pred_num[roi_idx]} ({pred_num_matched[roi_idx]}) pred (matched)"
            ax[pred_idx,roi_idx].set_title(title)

            for trk_idx in range(pred_valid.shape[1]):
                if not pred_valid[roi_idx,trk_idx]: continue
                if pred_pix_valid[roi_idx,trk_idx].sum() == 0: continue
                if pred_sct_valid[roi_idx,trk_idx].sum() == 0: continue

                trk_pix_x = pix_x[pred_pix_valid[roi_idx,trk_idx]]
                trk_sct_x = sct_x[pred_sct_valid[roi_idx,trk_idx]]

                trk_pix_y = pix_y[pred_pix_valid[roi_idx,trk_idx]]
                trk_sct_y = sct_y[pred_sct_valid[roi_idx,trk_idx]]
                
                pix_idx = np.argsort(np.abs(trk_pix_x))
                sct_idx = np.argsort(np.abs(trk_sct_x))

                if pred_has_match[roi_idx,trk_idx]:
                    color = "blue"
                else:
                    color = "red"

                ax[pred_idx,roi_idx].plot(trk_pix_x[pix_idx], trk_pix_y[pix_idx], color=color)
                ax[pred_idx,roi_idx].plot(trk_sct_x[sct_idx], trk_sct_y[sct_idx], color=color)
                ax[pred_idx,roi_idx].plot((trk_pix_x[pix_idx][-1], trk_sct_x[sct_idx][0]), 
                             (trk_pix_y[pix_idx][-1], trk_sct_y[sct_idx][0]), color=color)

    return fig