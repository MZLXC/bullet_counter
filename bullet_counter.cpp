#include <opencv2/opencv.hpp>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <vector>

using namespace cv;
using namespace std;
namespace fs = std::filesystem;

int main(int argc, char** argv) {
    string path = ".";
    bool saveMask = false;
    for (int i = 1; i < argc; ++i) {
        string a = argv[i];
        if (a == "--save-mask") saveMask = true;
        else if (a.rfind("--", 0) == 0) { if (i + 1 < argc) ++i; }
        else path = a;
    }

    vector<string> files;
    if (fs::is_directory(path)) {
        for (auto& e : fs::directory_iterator(path)) {
            if (!e.is_regular_file()) continue;
            string ext = e.path().extension().string();
            transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
            if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp")
                files.push_back(e.path().string());
        }
        sort(files.begin(), files.end());
    } else if (fs::is_regular_file(path)) {
        files.push_back(path);
    }

    auto pct = [](vector<float> v, float p) -> float {
        if (v.empty()) return 0.f;
        size_t i = min(v.size() - 1, size_t(p / 100.f * (v.size() - 1)));
        nth_element(v.begin(), v.begin() + i, v.end());
        return v[i];
    };

    for (auto& fp : files) {
        Mat img = imread(fp);
        if (img.empty()) continue;

        int h = img.rows, w = img.cols;
        if (max(h, w) > 1500) {
            double s = 1500.0 / max(h, w);
            resize(img, img, Size(int(w * s), int(h * s)));
            h = img.rows; w = img.cols;
        }

        Mat hsv;
        cvtColor(img, hsv, COLOR_BGR2HSV);
        vector<Mat> ch;
        split(hsv, ch);
        Mat H = ch[0], S = ch[1], V = ch[2];

        vector<float> vv;
        vv.reserve(h * w / 4);
        for (int y = 0; y < h; y += 2) {
            const uchar* pv = V.ptr<uchar>(y);
            for (int x = 0; x < w; x += 2) vv.push_back(pv[x]);
        }
        float Vhi = pct(vv, 82);

        float Vmin = max(65.f, Vhi * 0.35f);
        float Vmax = min(225.f, Vhi - 12.f);

        Mat mask = Mat::zeros(h, w, CV_8U);
        for (int y = 0; y < h; ++y) {
            const uchar* ph = H.ptr<uchar>(y);
            const uchar* ps = S.ptr<uchar>(y);
            const uchar* pv = V.ptr<uchar>(y);
            uchar* pm = mask.ptr<uchar>(y);
            for (int x = 0; x < w; ++x) {
                int hh = ph[x], ss = ps[x], vv0 = pv[x];
                if (hh < 24 || hh > 52) continue;
                if (ss < 35 || ss > 138) continue;
                if (vv0 < Vmin || vv0 > Vmax) continue;
                if (hh >= 44 && ss > 105) continue;
                if (hh <= 26 && ss > 120) continue;
                pm[x] = 255;
            }
        }

        int kOpen = max(5, int(round(min(h, w) / 260.0)) | 1);
        Mat kO = getStructuringElement(MORPH_ELLIPSE, Size(kOpen, kOpen));
        Mat k3 = getStructuringElement(MORPH_ELLIPSE, Size(3, 3));
        morphologyEx(mask, mask, MORPH_OPEN, kO);
        morphologyEx(mask, mask, MORPH_CLOSE, k3);

        vector<vector<Point>> cnts;
        vector<Vec4i> hier;
        findContours(mask, cnts, hier, RETR_CCOMP, CHAIN_APPROX_SIMPLE);
        double holeMax = max(15.0, 0.00006 * h * w);
        for (size_t i = 0; i < cnts.size(); ++i) {
            if (hier[i][3] != -1 && contourArea(cnts[i]) < holeMax)
                drawContours(mask, cnts, (int)i, Scalar(255), -1);
        }

        Mat dt0;
        distanceTransform(mask, dt0, DIST_L2, 5);

        Mat labels, stats, cent;
        int n = connectedComponentsWithStats(mask, labels, stats, cent, 8, CV_32S);
        if (n <= 1) {
            cout << fs::path(fp).filename().string() << " 检测到 0 颗\n";
            continue;
        }

        vector<double> sumH(n, 0), sumS(n, 0), sumV(n, 0);
        vector<float> maxDt(n, 0);
        vector<int> cnt(n, 0);

        for (int y = 0; y < h; ++y) {
            const uchar* ph = H.ptr<uchar>(y);
            const uchar* ps = S.ptr<uchar>(y);
            const uchar* pv = V.ptr<uchar>(y);
            const float* pd = dt0.ptr<float>(y);
            const int* pl = labels.ptr<int>(y);
            for (int x = 0; x < w; ++x) {
                int id = pl[x];
                if (id <= 0) continue;
                sumH[id] += ph[x];
                sumS[id] += ps[x];
                sumV[id] += pv[x];
                if (pd[x] > maxDt[id]) maxDt[id] = pd[x];
                ++cnt[id];
            }
        }

        struct Comp {
            int id, area;
            float r, asp, ext, sol, mh, ms, mv, cx, cy;
        };
        vector<Comp> comps;
        int minA = max(60, int(0.00008 * h * w));
        int maxA = int(0.025 * h * w);
        float minR = max(4.f, 0.0045f * min(h, w));

        for (int i = 1; i < n; ++i) {
            int area = stats.at<int>(i, CC_STAT_AREA);
            if (area < minA || area > maxA || cnt[i] == 0) continue;
            if (maxDt[i] < minR) continue;

            int ww = stats.at<int>(i, CC_STAT_WIDTH);
            int hh = stats.at<int>(i, CC_STAT_HEIGHT);
            float asp = float(max(ww, hh)) / max(1, min(ww, hh));
            float ext = float(area) / float(max(1, ww * hh));
            if (asp > 2.4f || ext < 0.32f) continue;

            vector<Point> pts;
            int x0 = stats.at<int>(i, CC_STAT_LEFT);
            int y0 = stats.at<int>(i, CC_STAT_TOP);
            for (int y = y0; y < y0 + hh; ++y) {
                const int* pl = labels.ptr<int>(y);
                for (int x = x0; x < x0 + ww; ++x)
                    if (pl[x] == i) pts.push_back(Point(x, y));
            }
            if (pts.size() < 8) continue;
            vector<Point> hull;
            convexHull(pts, hull);
            float sol = float(area / max(1.0, contourArea(hull)));
            if (sol < 0.62f) continue;

            float mh = float(sumH[i] / cnt[i]);
            float ms = float(sumS[i] / cnt[i]);
            float mv = float(sumV[i] / cnt[i]);

            if (ms > 128.f) continue;
            if (mv < Vmin * 1.05f || mv > Vhi - max(8.f, 0.04f * Vhi)) continue;

            comps.push_back({
                i, area, maxDt[i], asp, ext, sol, mh, ms, mv,
                float(cent.at<double>(i, 0)), float(cent.at<double>(i, 1))
            });
        }

        if (comps.empty()) {
            cout << fs::path(fp).filename().string() << " 检测到 0 颗\n";
            continue;
        }

        vector<float> rs;
        for (auto& c : comps) rs.push_back(c.r);
        float bestR = pct(rs, 50);
        for (int it = 0; it < 4; ++it) {
            vector<float> sub;
            for (auto& c : comps)
                if (c.r > bestR * 0.45f && c.r < bestR * 1.75f) sub.push_back(c.r);
            if (sub.empty()) break;
            bestR = pct(sub, 50);
        }
        if (bestR < 3.f) continue;

        vector<Comp> stage;
        for (auto& c : comps) {
            if (c.r < bestR * 0.36f || c.r > bestR * 1.80f) continue;
            stage.push_back(c);
        }
        if (stage.empty()) continue;

        vector<float> vh, vs2, vv2;
        for (auto& c : stage) {
            vh.push_back(c.mh);
            vs2.push_back(c.ms);
            vv2.push_back(c.mv);
        }
        float mh0 = pct(vh, 50), ms0 = pct(vs2, 50), mv0 = pct(vv2, 50);
        vector<float> dh, ds, dv;
        for (auto& c : stage) {
            dh.push_back(fabs(c.mh - mh0));
            ds.push_back(fabs(c.ms - ms0));
            dv.push_back(fabs(c.mv - mv0));
        }
        float madH = pct(dh, 50) * 1.4826f + 1e-3f;
        float madS = pct(ds, 50) * 1.4826f + 1e-3f;
        float madV = pct(dv, 50) * 1.4826f + 1e-3f;

        Mat clean = Mat::zeros(h, w, CV_8U);
        vector<Comp> keptComp;
        for (auto& c : stage) {
            if (fabs(c.mh - mh0) > max(3.2f * madH, 6.5f)) continue;
            if (fabs(c.ms - ms0) > max(3.2f * madS, 24.f)) continue;
            if (fabs(c.mv - mv0) > max(3.2f * madV, 30.f)) continue;
            clean.setTo(255, labels == c.id);
            keptComp.push_back(c);
        }

        if (countNonZero(clean) == 0) {
            cout << fs::path(fp).filename().string() << " 检测到 0 颗\n";
            continue;
        }

        if (saveMask) {
            string stem = fs::path(fp).stem().string();
            imwrite(stem + "_mask.png", clean);
        }

        Mat dt;
        distanceTransform(clean, dt, DIST_L2, 5);

        struct Det { float x, y, r; };
        vector<Det> cand;
        float singleMaxA = 3.1415926f * bestR * bestR * 1.75f;

        for (auto& c : keptComp) {
            int x0 = stats.at<int>(c.id, CC_STAT_LEFT);
            int y0 = stats.at<int>(c.id, CC_STAT_TOP);
            int ww = stats.at<int>(c.id, CC_STAT_WIDTH);
            int hh = stats.at<int>(c.id, CC_STAT_HEIGHT);

            if (c.area <= singleMaxA) {
                float bd = -1, bx = c.cx, by = c.cy;
                for (int y = y0; y < y0 + hh; ++y) {
                    const int* pl = labels.ptr<int>(y);
                    const float* pd = dt.ptr<float>(y);
                    for (int x = x0; x < x0 + ww; ++x) {
                        if (pl[x] == c.id && pd[x] > bd) {
                            bd = pd[x]; bx = float(x); by = float(y);
                        }
                    }
                }
                cand.push_back({bx, by, max(2.f, bd)});
            } else {
                vector<Det> local;
                int rx0 = max(1, x0 - 1), rx1 = min(w - 2, x0 + ww);
                int ry0 = max(1, y0 - 1), ry1 = min(h - 2, y0 + hh);
                for (int y = ry0; y <= ry1; ++y) {
                    const int* pl = labels.ptr<int>(y);
                    const float* pd = dt.ptr<float>(y);
                    for (int x = rx0; x <= rx1; ++x) {
                        if (pl[x] != c.id) continue;
                        float d = pd[x];
                        if (d < bestR * 0.36f) continue;
                        bool isMax = true;
                        for (int dy = -1; dy <= 1 && isMax; ++dy)
                            for (int dx = -1; dx <= 1; ++dx)
                                if (dt.at<float>(y + dy, x + dx) > d + 1e-4f) {
                                    isMax = false; break;
                                }
                        if (isMax) local.push_back({float(x), float(y), d});
                    }
                }
                sort(local.begin(), local.end(), [](const Det& a, const Det& b) {
                    return a.r > b.r;
                });
                vector<Det> lk;
                for (auto& p : local) {
                    bool ok = true;
                    for (auto& q : lk) {
                        float dx = p.x - q.x, dy = p.y - q.y;
                        if (dx * dx + dy * dy < (1.05f * bestR) * (1.05f * bestR)) {
                            ok = false; break;
                        }
                    }
                    if (ok) lk.push_back(p);
                }
                for (auto& p : lk) cand.push_back(p);
            }
        }

        sort(cand.begin(), cand.end(), [](const Det& a, const Det& b) {
            return a.r > b.r;
        });

        vector<Det> kept;
        float mergeD = bestR * 1.12f;
        for (auto& d : cand) {
            bool ok = true;
            for (auto& q : kept) {
                float dx = d.x - q.x, dy = d.y - q.y;
                if (dx * dx + dy * dy < mergeD * mergeD) {
                    ok = false; break;
                }
            }
            if (ok) kept.push_back(d);
        }

        Mat out = img.clone();
        int br = max(10, int(round(bestR * 1.42f)));
        for (size_t i = 0; i < kept.size(); ++i) {
            int curBr = max(br, int(round(kept[i].r * 1.35f)));
            int x1 = int(round(kept[i].x - curBr));
            int y1 = int(round(kept[i].y - curBr));
            int x2 = int(round(kept[i].x + curBr));
            int y2 = int(round(kept[i].y + curBr));
            rectangle(out, Point(x1, y1), Point(x2, y2), Scalar(0, 0, 255), 2);
            putText(out, to_string(i + 1), Point(x1, max(14, y1 - 4)),
                    FONT_HERSHEY_SIMPLEX, 0.5, Scalar(255, 0, 0), 1, LINE_AA);
        }
        putText(out, "Count:" + to_string(kept.size()), Point(12, 30),
                FONT_HERSHEY_SIMPLEX, 0.85, Scalar(0, 0, 255), 2, LINE_AA);

        string stem = fs::path(fp).stem().string();
        imwrite(stem + "_result.jpg", out);
        cout << fs::path(fp).filename().string() << " 检测到 " << kept.size() << " 颗\n";
    }

    return 0;
}
