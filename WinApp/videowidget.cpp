#include "videowidget.h"

#include <algorithm>
#include <cmath>

#include <QMouseEvent>
#include <QPainter>
#include <QPolygonF>

namespace {
	constexpr double kHitRadius = 12.0;  // 抓取四角的命中半径（像素）
}

VideoWidget::VideoWidget(QWidget* parent) : QWidget(parent) {
	setMinimumSize(320, 240);
	setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
}

void VideoWidget::setImage(const QImage& image) {
	image_ = image;
	update();
}

void VideoWidget::setQuad(const imgcore::Quad& quad) {
	if (dragging_ >= 0) return;  // 拖拽中保留用户正在调整的顶点，避免被每帧检测结果覆盖
	quad_ = quad;
	hasQuad_ = quad.valid;
	update();
}

void VideoWidget::setQuadEditedCallback(QuadEditedCallback callback) {
	onQuadEdited_ = std::move(callback);
}

QRectF VideoWidget::imageRect() const {
	if (image_.isNull()) return {};

	const double sw = static_cast<double>(width()) / image_.width();
	const double sh = static_cast<double>(height()) / image_.height();
	const double s = std::min(sw, sh);

	const double w = image_.width() * s;
	const double h = image_.height() * s;
	return QRectF((width() - w) * 0.5, (height() - h) * 0.5, w, h);
}

QPointF VideoWidget::toWidget(const QPointF& imagePoint) const {
	const QRectF r = imageRect();
	return QPointF(r.left() + imagePoint.x() / image_.width() * r.width(),
		r.top() + imagePoint.y() / image_.height() * r.height());
}

QPointF VideoWidget::toImage(const QPointF& widgetPoint) const {
	const QRectF r = imageRect();
	if (r.width() < 1.0 || r.height() < 1.0) return {};

	double x = (widgetPoint.x() - r.left()) / r.width() * image_.width();
	double y = (widgetPoint.y() - r.top()) / r.height() * image_.height();
	x = std::clamp(x, 0.0, static_cast<double>(image_.width()));
	y = std::clamp(y, 0.0, static_cast<double>(image_.height()));
	return QPointF(x, y);
}

void VideoWidget::paintEvent(QPaintEvent* /*event*/) {
	QPainter p(this);
	p.fillRect(rect(), Qt::black);

	if (image_.isNull()) {
		p.setPen(Qt::gray);
		p.drawText(rect(), Qt::AlignCenter, tr("Waiting for camera..."));
		return;
	}

	p.drawImage(imageRect(), image_);

	if (!hasQuad_) return;

	p.setRenderHint(QPainter::Antialiasing, true);

	QPolygonF poly;
	for (int i = 0; i < 4; ++i) {
		poly << toWidget(QPointF(quad_.x[static_cast<size_t>(i)], quad_.y[static_cast<size_t>(i)]));
	}

	p.setPen(QPen(QColor(0, 200, 0), 2));
	p.setBrush(Qt::NoBrush);
	p.drawPolygon(poly);

	for (int i = 0; i < 4; ++i) {
		const QPointF center = poly.at(i);
		p.setPen(QPen(QColor(0, 200, 0), 1));
		p.setBrush(i == dragging_ ? QColor(255, 200, 0) : QColor(0, 200, 0));
		p.drawEllipse(center, 6.0, 6.0);
	}
}

int VideoWidget::hitTest(const QPointF& widgetPoint) const {
	if (!hasQuad_) return -1;
	for (int i = 0; i < 4; ++i) {
		const QPointF center = toWidget(QPointF(quad_.x[static_cast<size_t>(i)], quad_.y[static_cast<size_t>(i)]));
		const QPointF d = widgetPoint - center;
		if (std::hypot(d.x(), d.y()) <= kHitRadius) return i;
	}
	return -1;
}

void VideoWidget::mousePressEvent(QMouseEvent* event) {
	dragging_ = hitTest(event->position());
	if (dragging_ >= 0) {
		event->accept();
		update();
	}
	else {
		QWidget::mousePressEvent(event);
	}
}

void VideoWidget::mouseMoveEvent(QMouseEvent* event) {
	if (dragging_ < 0) {
		QWidget::mouseMoveEvent(event);
		return;
	}

	const QPointF p = toImage(event->position());
	const float px = static_cast<float>(p.x());
	const float py = static_cast<float>(p.y());
	quad_.x[static_cast<size_t>(dragging_)] = px;
	quad_.y[static_cast<size_t>(dragging_)] = py;

	// 拖动可能改变角点的相对位置（例如把左上角拖到右下），每次移动都按 TL/TR/BR/BL
	// 重新排序；排序后拖动点可能换了下标，需要把 dragging_ 跟着更新。
	imgcore::sortQuadCorners(quad_);
	for (int i = 0; i < 4; ++i) {
		if (std::fabs(quad_.x[static_cast<size_t>(i)] - px) < 1e-3f &&
			std::fabs(quad_.y[static_cast<size_t>(i)] - py) < 1e-3f) {
			dragging_ = i;
			break;
		}
	}

	update();
	if (onQuadEdited_) onQuadEdited_(quad_);
	event->accept();
}

void VideoWidget::mouseReleaseEvent(QMouseEvent* event) {
	if (dragging_ >= 0) {
		dragging_ = -1;
		update();
		event->accept();
		if (onQuadEdited_) onQuadEdited_(quad_);
	}
	else {
		QWidget::mouseReleaseEvent(event);
	}
}
